import numpy as np

def wrap_angle(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi

def rotation_matrix_2d(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]])

def rmse(estimated, ground_truth):
    diff = estimated - ground_truth
    return float(np.sqrt(np.mean(np.sum(diff**2, axis=1))))

def mahalanobis_distance(x, mu, Sigma):
    diff = x - mu
    return float(diff @ np.linalg.inv(Sigma) @ diff)