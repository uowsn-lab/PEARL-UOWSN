import unittest
from math import cos, radians, sin

from auv_recovery.optical import OpticalHead, channel_gain


class OpticalTests(unittest.TestCase):
    def test_fov_boundary_rotation_and_directional_asymmetry(self):
        source = self.head((0, 0, 0), (1, 0, 0), (0, 1, 0))
        angle = radians(30)
        target = self.head((2 * cos(angle), 0, 2 * sin(angle)),
                           (-cos(angle), 0, -sin(angle)), (-cos(angle), 0, -sin(angle)))
        gain = channel_gain(source, target, 0.1)
        self.assertGreater(gain, 0)
        self.assertEqual(channel_gain(target, source, 0.1), 0)
        rotated_source = self.head((0, 0, 0), (0, 0, 1), (0, 1, 0))
        rotated_target = self.head((2 * sin(angle), 0, 2 * cos(angle)),
                                   (-sin(angle), 0, -cos(angle)), (-sin(angle), 0, -cos(angle)))
        self.assertAlmostEqual(channel_gain(rotated_source, rotated_target, 0.1), gain)
        outside = radians(30.01)
        target = self.head((2 * cos(outside), 0, 2 * sin(outside)),
                           (-cos(outside), 0, -sin(outside)), (-cos(outside), 0, -sin(outside)))
        self.assertEqual(channel_gain(source, target, 0.1), 0)

    def head(self, position, tx_axis, rx_axis):
        return OpticalHead(position, tx_axis, rx_axis, 30, 45, 0.01)

    def test_facing_link_and_receiver_back_facing(self):
        source = self.head((0, 0, 0), (1, 0, 0), (1, 0, 0))
        target = self.head((2, 0, 0), (-1, 0, 0), (-1, 0, 0))
        self.assertGreater(channel_gain(source, target, 0.1), 0)
        reversed_rx = self.head((2, 0, 0), (-1, 0, 0), (1, 0, 0))
        self.assertEqual(channel_gain(source, reversed_rx, 0.1), 0)

    def test_outside_led_cone_and_occlusion(self):
        source = self.head((0, 0, 0), (1, 0, 0), (1, 0, 0))
        target = self.head((0, 0, 2), (0, 0, -1), (0, 0, -1))
        self.assertEqual(channel_gain(source, target, 0.1), 0)
        target = self.head((2, 0, 0), (-1, 0, 0), (-1, 0, 0))
        self.assertEqual(channel_gain(source, target, 0.1, visible=False), 0)

    def test_distance_loss_and_invalid_geometry(self):
        source = self.head((0, 0, 0), (1, 0, 0), (1, 0, 0))
        near = self.head((2, 0, 0), (-1, 0, 0), (-1, 0, 0))
        far = self.head((4, 0, 0), (-1, 0, 0), (-1, 0, 0))
        self.assertGreater(channel_gain(source, near, 0.1), channel_gain(source, far, 0.1))
        with self.assertRaises(ValueError):
            self.head((0, 0, 0), (0, 0, 0), (1, 0, 0))
        with self.assertRaises(ValueError):
            channel_gain(source, source, 0.1)
