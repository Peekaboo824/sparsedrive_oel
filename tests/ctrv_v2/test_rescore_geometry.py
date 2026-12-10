"""Geometry regression for the V2 planning rescore ego-box offset."""
import unittest
from unittest.mock import patch

import torch
from mmcv import Config

from projects.mmdet3d_plugin.core.box3d import X, Y, YAW
from projects.mmdet3d_plugin.models.motion.decoder import HierarchicalPlanningDecoder


class RescoreGeometryTests(unittest.TestCase):
    @staticmethod
    def run_rescore(decoder):
        # Two distinct candidate directions make a row/column indexing mix-up visible.
        plan_reg = torch.tensor([[[[0., 1.]], [[2., 0.]]]])
        plan_cls = torch.tensor([[2., 1.]])
        motion_cls = torch.ones(1, 4, 1)
        motion_reg = torch.zeros(1, 4, 1, 1, 2)
        det_anchors = torch.zeros(1, 4, 11)
        det_confidence = torch.ones(1, 4)
        captured = []

        def capture(ego, motion):
            captured.append(ego.clone())
            return torch.zeros(len(ego), device=ego.device, dtype=torch.bool)

        with patch('projects.mmdet3d_plugin.models.motion.decoder.check_collision',
                   side_effect=capture):
            result = decoder.rescore(plan_cls, plan_reg, motion_cls,
                                     motion_reg, det_anchors, det_confidence)
        torch.testing.assert_close(result, plan_cls)
        return captured[0]

    def test_v2_shifts_every_box_xy_along_its_own_yaw(self):
        decoder = HierarchicalPlanningDecoder(
            ego_fut_ts=1, ego_fut_mode=2, use_rescore=True)
        decoder.correct_ego_box_offset = True
        boxes = self.run_rescore(decoder)
        self.assertEqual(tuple(boxes.shape), (8, 7))
        expected = torch.tensor([[0., 1.], [2., 0.]]).repeat(4, 1)
        yaw = torch.tensor([torch.pi / 2, 0.]).repeat(4)
        expected[:, X] += 0.5 * yaw.cos()
        expected[:, Y] += 0.5 * yaw.sin()
        torch.testing.assert_close(boxes[:, [X, Y]], expected, atol=1e-6, rtol=0)
        torch.testing.assert_close(boxes[:, YAW], yaw, atol=1e-6, rtol=0)
        torch.testing.assert_close(boxes[:, 2:6],
                                   torch.tensor([[0., 4.488, 1.903, 1.716]]).repeat(8, 1),
                                   atol=1e-6, rtol=0)

    def test_existing_oel_default_stays_legacy(self):
        decoder = HierarchicalPlanningDecoder(
            ego_fut_ts=1, ego_fut_mode=2, use_rescore=True)
        self.assertFalse(decoder.correct_ego_box_offset)

    def test_opt_in_config_enables_fix_without_changing_existing_configs(self):
        old = Config.fromfile('projects/configs/sparsedrive_small_stage2.py')
        old_decoder = old.model.head.motion_plan_head.planning_decoder
        self.assertFalse(old_decoder.get('correct_ego_box_offset', False))
        for suffix, weight in [('lambda001', .01), ('lambda003', .03)]:
            path = f'projects/configs/sparsedrive_small_stage2_ctrv_v2_top20_r2_{suffix}'
            v2 = Config.fromfile(path + '.py')
            new = Config.fromfile(path + '_rescore_fixed.py')
            v2_decoder = v2.model.head.motion_plan_head.planning_decoder
            new_decoder = new.model.head.motion_plan_head.planning_decoder
            self.assertFalse(v2_decoder.get('correct_ego_box_offset', False))
            self.assertTrue(new_decoder.correct_ego_box_offset)
            self.assertEqual(new.model.evo_cfg.lambda_dyn, weight)
            new_decoder.pop('correct_ego_box_offset')
            self.assertEqual(new._cfg_dict, v2._cfg_dict)


if __name__ == '__main__':
    unittest.main()
