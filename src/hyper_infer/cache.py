# Copyright 2026 HyperInfer Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Bounded KV page pool. Only committed, immutable prompt pages enter the prefix index."""

from array import array
from collections import OrderedDict
from dataclasses import dataclass, field
from hashlib import sha256

import torch


@dataclass
class PageTable:
    """One sequence's page references and lazily published prompt prefixes."""

    pages: list[int] = field(default_factory=list)
    published: int = 0
    digest: bytes = b""


class KVCacheManager:
    """Store K and V once per layer in pages shared by reference count."""

    def __init__(self, num_pages: int, page_size: int, model: torch.nn.Module, prefix_caching: bool) -> None:
        cfg = model.config
        weight = model.model.embed_tokens.weight
        self.size = page_size
        self.capacity = num_pages
        self.prefix_caching = prefix_caching
        shape = (cfg.num_hidden_layers, 2, num_pages * page_size, cfg.num_key_value_heads, cfg.head_dim)
        self.storage = weight.new_empty(shape)
        self._refs = [0] * num_pages
        self._idle = OrderedDict.fromkeys(range(num_pages))
        self._prefix: dict[bytes, int] = {}
        self._keys: dict[int, bytes] = {}

    @property
    def in_use(self) -> int:
        """Number of distinct pages pinned by live requests."""
        return self.capacity - len(self._idle)

    @property
    def cached(self) -> int:
        """Number of complete indexed prompt pages, including idle pages."""
        return len(self._prefix)

    def clear(self) -> None:
        """Invalidate all prefix hits between model versions."""
        if self.in_use:
            raise RuntimeError("cannot clear referenced KV pages")
        self._keys.clear()
        self._prefix.clear()

    def _digest(self, table: PageTable, prompt: tuple[int, ...]) -> bytes:
        offset = table.published * self.size
        block = array("q", prompt[offset : offset + self.size])
        return sha256(table.digest + block.tobytes()).digest()

    def acquire(self, table: PageTable, prompt: tuple[int, ...], namespace: str) -> int:
        """Pin a reusable prefix, leaving at least one input for next-token logits."""
        if not self.prefix_caching:
            return 0
        table.digest = sha256(namespace.encode()).digest()
        for _ in range((len(prompt) - 1) // self.size):
            key = self._digest(table, prompt)
            page = self._prefix.get(key)
            if page is None:
                break
            self._idle.pop(page, None)
            self._refs[page] += 1
            table.pages.append(page)
            table.published += 1
            table.digest = key
        return table.published * self.size

    def extend(self, table: PageTable, length: int) -> None:
        """Allocate writes from unused pages first, then evict idle prefixes in LRU order."""
        while len(table.pages) * self.size < length:
            if not self._idle:
                raise RuntimeError("KV reservation invariant violated")
            page, _ = self._idle.popitem(last=False)
            if page in self._keys:
                del self._prefix[self._keys.pop(page)]
            self._refs[page] = 1
            table.pages.append(page)

    def publish(self, table: PageTable, prompt: tuple[int, ...], computed: int) -> None:
        """Publish only full prompt pages after successful execution across all layers."""
        if not self.prefix_caching:
            return
        while table.published < min(computed, len(prompt)) // self.size:
            page = table.pages[table.published]
            key = self._digest(table, prompt)
            if key not in self._prefix:
                self._prefix[key] = page
                self._keys[page] = key
            table.digest = key
            table.published += 1

    def release(self, table: PageTable) -> None:
        """Unpin all pages owned by a finished sequence."""
        for page in table.pages:
            self._refs[page] -= 1
            if self._refs[page] == 0:
                self._idle[page] = None
                if page not in self._keys:
                    self._idle.move_to_end(page, last=False)
        table.pages.clear()
