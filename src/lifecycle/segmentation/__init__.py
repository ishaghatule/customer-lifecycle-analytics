"""User segmentation module: RFM scoring and behavioral clustering."""

from lifecycle.segmentation.clustering import BehavioralSegmenter
from lifecycle.segmentation.rfm import RFMSegmenter

__all__ = ["RFMSegmenter", "BehavioralSegmenter"]
