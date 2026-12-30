"""Official ALOHA/ACT sampling: one random timestep from each episode per epoch."""
from __future__ import annotations

from collections.abc import Iterator

import torch


class OneTimestepPerEpisodeSampler(torch.utils.data.Sampler[int]):
    """Yield one random frame index from each selected episode, once per epoch.

    Indices are relative to the filtered LeRobot dataset, which is what
    ``LeRobotDataset.__getitem__`` expects when ``episodes`` is a subset.
    """

    def __init__(self, dataset, shuffle: bool = True):
        episode_ids = list(dataset.episodes) if dataset.episodes is not None else list(range(dataset.num_episodes))
        spans: list[tuple[int, int]] = []
        relative = 0
        for episode_index in episode_ids:
            length = int(dataset.meta.episodes[episode_index]["length"])
            if length <= 0:
                raise ValueError(f"episode {episode_index} has length {length}")
            spans.append((relative, length))
            relative += length
        if relative != dataset.num_frames:
            raise ValueError(f"episode spans cover {relative} frames, dataset has {dataset.num_frames}")
        self.spans = spans
        self.shuffle = shuffle
        self.episode_ids = episode_ids

    def __iter__(self) -> Iterator[int]:
        chosen = []
        for start, length in self.spans:
            offset = int(torch.randint(0, length, (1,)).item())
            chosen.append(start + offset)
        if self.shuffle:
            order = torch.randperm(len(chosen)).tolist()
            chosen = [chosen[i] for i in order]
        yield from chosen

    def __len__(self) -> int:
        return len(self.spans)
