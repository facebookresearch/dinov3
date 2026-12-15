# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

import unittest

import numpy as np
import torch

from dinov3.eval.data import get_labels


class Targets:
    def __init__(self, labels, target_transform=None):
        self.labels = labels
        self.target_transform = target_transform

    def get_targets(self):
        return self.labels


class TestGetLabels(unittest.TestCase):
    def tearDown(self):
        get_labels.cache_clear()

    def test_strided_targets(self):
        entries = np.array([(1, 4), (2, 0), (3, 4)], dtype=[("index", "<u4"), ("class_index", "<u4")])
        entries.flags.writeable = False
        labels = get_labels(Targets(entries["class_index"]))
        torch.testing.assert_close(labels, torch.tensor([4, 0, 4]))

    def test_cached_labels_are_independent(self):
        values = np.arange(3, dtype=np.int64)
        dataset = Targets(values)
        labels = get_labels(dataset)
        values[0] = 42
        torch.testing.assert_close(labels, torch.arange(3))
        self.assertIs(get_labels(dataset), labels)

    def test_masked_targets(self):
        values = np.ma.array([3, 1, 4], mask=[False, True, False])
        expected = torch.stack([torch.tensor(value, dtype=int) for value in values])
        torch.testing.assert_close(get_labels(Targets(values)), expected)

    def test_target_transform(self):
        dataset = Targets(np.array([0, 1], dtype=np.uint32), lambda label: [1 - int(label), int(label)])
        torch.testing.assert_close(get_labels(dataset), torch.tensor([[1, 0], [0, 1]]))
