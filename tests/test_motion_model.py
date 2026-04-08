import numpy as np
import pytest
from slam.motion_model import predict_pose, motion_jacobian_F, motion_noise_covariance

class TestPredictPose:
    def test_straight_line(self):
        pose = predict_pose(np.array([0.,0.,0.]), u=[1.,0.], dt=1.)
        np.testing.assert_allclose(pose, [1.,0.,0.], atol=1e-9)

    def test_full_circle(self):
        pose = predict_pose(np.array([0.,0.,0.]), u=[np.pi, np.pi], dt=2.)
        np.testing.assert_allclose(pose[:2], [0.,0.], atol=1e-6)

    def test_heading_update(self):
        pose = predict_pose(np.array([0.,0.,0.]), u=[0.,1.], dt=0.5)
        assert abs(pose[2] - 0.5) < 1e-9

    def test_wrap_angle(self):
        pose = predict_pose(np.array([0.,0.,3.]), u=[0.,1.], dt=1.)
        assert -np.pi <= pose[2] <= np.pi

class TestMotionJacobian:
    def test_identity_when_no_motion(self):
        F = motion_jacobian_F(np.zeros(7), u=[0.,0.], dt=0.1)
        np.testing.assert_array_almost_equal(F, np.eye(7))

    def test_landmark_block_is_identity(self):
        mu = np.array([1.,2.,0.5, 10.,5., -3.,7.])
        F  = motion_jacobian_F(mu, u=[1.,0.5], dt=0.1)
        np.testing.assert_array_almost_equal(F[3:,3:], np.eye(4))

class TestMotionNoise:
    def test_positive_semidefinite(self):
        Q = motion_noise_covariance(u=[1.,0.5], dt=0.1,
                                     alphas=np.array([0.1,0.05,0.05,0.01]))
        assert np.all(np.linalg.eigvalsh(Q) >= 0)