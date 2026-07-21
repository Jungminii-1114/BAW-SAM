import cv2
import numpy as np
from enum import Enum 
from dataclasses import dataclass

from matplotlib.pyplot as plt


@dataclass
class Morphological:
    level: int


@dataclass
class 

retval, labels, stats, centroids = cv2.connectedComponents(B_l.astype(np.uint8), connectivity=8)