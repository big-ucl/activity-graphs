"""This module contains UserDataset, the users of one split, and the split/transform cache fingerprints."""

import hashlib
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from activitygraphs.config import Config
from activitygraphs.datasets.batch import UserRows
from activitygraphs.datasets.users import Users
from activitygraphs.tensors import Fingerprint, read_tensors_fingerprint, tensors_path


class UserDataset(torch.utils.data.Dataset):
    """The users of one split, one item per user.

    Each item holds the ``UserRows`` of one user.

    The rows also count the visits of the earlier members of the user's household. The earlier members are drawn from
    the other members of the household in the split.

    Args:
        users: Every user of the survey.
        indices: Dataset indices of the users of the split.
        random_member_order: Draw the earlier members of each user at random on every read, as the members before
            the user in a uniformly random order of the household. Off, the earlier members are the members with a
            lower dataset index.

    Attributes:
        users: The users of the split, in the order of ``indices``.
        user_idx: Dataset index of each user of the split, ``[num_split_users]``.
        random_member_order: Whether the earlier members are drawn at random on every read.
        member_idx: Position in the split of each user, sorted by household and then by dataset index,
            ``[num_split_users]``.
        household_start_idx: For each user of the split, the first entry of ``member_idx`` of the user's household,
            ``[num_split_users]``.
        num_members: For each user of the split, the number of members of the user's household in the split,
            ``[num_split_users]``.
        num_members_before: For each user of the split, the number of members of the user's household in the split
            with a lower dataset index, ``[num_split_users]``.
    """

    def __init__(self, users: Users, indices: list[int], random_member_order: bool):
        self.users = users.subset(indices)
        self.user_idx = torch.as_tensor(indices, dtype=torch.long)
        self.random_member_order = random_member_order
        self.member_idx, self.household_start_idx, self.num_members, self.num_members_before = _household_members(
            self.users.group_ids, self.user_idx
        )

    def __len__(self) -> int:
        """Return the number of users of the split."""
        return len(self.user_idx)

    def __getitem__(self, index: int) -> UserRows:
        """Return the rows of the ``index``-th user of the split."""
        users = self.users

        return UserRows(
            user_idx=self.user_idx[index],
            home_node=users.home_node[index],
            visited=users.visited[index],
            attributes=users.attributes[index],
            attributes_cat=users.attributes_cat[index],
            anchor_nodes=users.anchor_nodes[index],
            anchor_status=users.anchor_status[index],
            household=users.household[index],
            household_visits=self.household_visits(index),
        )

    def household_visits(self, index: int) -> torch.Tensor:
        """Return, for each node, the number of earlier members of the ``index``-th user's household who visited it.

        The user's own visits are never counted. A user alone in the household gets zeros.

        Returns:
            Float tensor of shape ``[num_nodes]``.
        """
        start_idx = int(self.household_start_idx[index])
        num_members = int(self.num_members[index])
        num_members_before = int(self.num_members_before[index])
        member_idx = self.member_idx[start_idx : start_idx + num_members]

        if self.random_member_order:
            other_member_idx = torch.cat([member_idx[:num_members_before], member_idx[num_members_before + 1 :]])
            num_earlier = int(torch.randint(num_members, ()))
            draw_order = torch.randperm(num_members - 1)
            earlier_idx = other_member_idx[draw_order[:num_earlier]]
        else:
            earlier_idx = member_idx[:num_members_before]

        return self.users.visited[earlier_idx].sum(dim=0)


def _household_members(
    group_ids: torch.Tensor, user_idx: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return the members of the household of each user of a split, ordered by dataset index.

    Args:
        group_ids: Household of each user of the split, ``[num_split_users]``.
        user_idx: Dataset index of each user of the split, ``[num_split_users]``.

    Returns:
        Tuple ``(member_idx, household_start_idx, num_members, num_members_before)``, as the attributes of
        ``UserDataset``.
    """
    num_users = len(user_idx)
    sort_keys = (user_idx.numpy(), group_ids.numpy())
    member_idx = torch.as_tensor(np.lexsort(sort_keys), dtype=torch.long)
    sorted_group_ids = group_ids[member_idx]
    _, household_idx, num_household_members = torch.unique_consecutive(
        sorted_group_ids, return_inverse=True, return_counts=True
    )
    first_member_idx = torch.cumsum(num_household_members, dim=0) - num_household_members
    sorted_start_idx = first_member_idx[household_idx]
    sorted_position = torch.arange(num_users)

    household_start_idx = torch.empty(num_users, dtype=torch.long)
    num_members = torch.empty(num_users, dtype=torch.long)
    num_members_before = torch.empty(num_users, dtype=torch.long)
    household_start_idx[member_idx] = sorted_start_idx
    num_members[member_idx] = num_household_members[household_idx]
    num_members_before[member_idx] = sorted_position - sorted_start_idx

    return member_idx, household_start_idx, num_members, num_members_before


# =========================================
# Fingerprints
# =========================================


def read_fingerprint(cfg: Config, project_root: Path) -> Fingerprint:
    """Return the ``_dataset_fingerprint`` of the cached tensors of ``cfg``, without loading them.

    Raises:
        FileNotFoundError: Any of the tensor files is not cached.
    """
    tensors_fp = read_tensors_fingerprint(tensors_path(cfg.data, project_root))

    return _dataset_fingerprint(cfg, tensors_fp)


def _dataset_fingerprint(cfg: Config, tensors_fp: Fingerprint) -> Fingerprint:
    """Return the fingerprint the split and transform caches are checked against: ``tensors_fp`` and the data config.

    Only ``cfg.data`` is hashed, so training hyperparameters do not invalidate the caches.
    """
    config_str = OmegaConf.to_yaml(cfg.data, resolve=True, sort_keys=True)

    return tensors_fp | {"data_config": hashlib.blake2b(config_str.encode(), digest_size=16).hexdigest()}
