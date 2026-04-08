import numpy as np
import pytest
from slam.ekf_slam import EKFSLAM

@pytest.fixture
def config():
    return {
        "motion":  {"alpha1":0.1,"alpha2":0.05,"alpha3":0.05,"alpha4":0.01,"dt":0.1},
        "sensor":  {"range_noise_std":0.5,"bearing_noise_std":0.087,"max_range":30.,"fov":6.28},
        "ekf":     {"init_landmark_cov":500.,"init_robot_cov":0.001},
        "data_association": {"method":"ml","gate_threshold":5.991,
                             "new_landmark_threshold":100.,"max_landmarks":50},
        "output":  {"log_level":"WARNING","save_results":False,
                    "results_dir":"results","plot_realtime":False,"plot_interval":50},
    }

def test_initial_state(config):
    slam = EKFSLAM(config)
    assert slam.state_size == 3
    assert slam.n_landmarks == 0
    np.testing.assert_array_equal(slam.robot_pose, [0,0,0])

def test_predict_grows_uncertainty(config):
    slam = EKFSLAM(config)
    tr0  = np.trace(slam._Sigma)
    slam.predict(np.array([1.,0.3]), dt=0.1)
    assert np.trace(slam._Sigma) > tr0

def test_new_landmark_added(config):
    slam = EKFSLAM(config)
    slam.predict(np.array([0.,0.]), dt=0.1)
    slam.update([(np.array([5.,0.1]), None)])
    assert slam.n_landmarks == 1
    assert slam.state_size == 5

def test_repeated_obs_reduces_uncertainty(config):
    slam = EKFSLAM(config)
    slam.predict(np.array([0.,0.]), dt=0.1)
    slam.update([(np.array([5.,0.]), 0)])
    tr0 = np.trace(slam._Sigma)
    slam.update([(np.array([5.,0.]), 0)])
    assert np.trace(slam._Sigma) < tr0

def test_covariance_stays_symmetric(config):
    slam = EKFSLAM(config)
    slam.predict(np.array([1.,0.2]), dt=0.1)
    slam.update([(np.array([3.,0.5]), 0)])
    diff = slam._Sigma - slam._Sigma.T
    np.testing.assert_array_almost_equal(diff, np.zeros_like(diff), decimal=10)

def test_max_landmarks_cap(config):
    config["data_association"]["max_landmarks"] = 3
    slam = EKFSLAM(config)
    slam.predict(np.array([0.,0.]), dt=0.1)
    for i in range(10):
        slam.update([(np.array([float(i+2), 0.1*i]), None)])
    assert slam.n_landmarks <= 3