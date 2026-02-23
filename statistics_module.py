from typing import List
import math
from collections import Counter


class StatisticsError(Exception):
    """
    Custom exception used to report errors related to
    invalid statistical operations, such as empty data.
    """
    pass


class Statistics:
    """
    This class provides basic statistical functions that are
    used by the similarity engine when computing similarity
    metrics such as Pearson correlation.
    """

    @staticmethod
    def mean(values: List[float]) -> float:
        """
        This function calculates the average value of a list of numbers.
        It is used as a building block for other statistical calculations.
        """
        if not values:
            raise StatisticsError("Empty list for mean")
        return sum(values) / len(values)

    @staticmethod
    def variance(values: List[float]) -> float:
        """
        This function calculates the variance of a list of numbers.
        It measures how spread out the values are around the mean.
        """
        if not values:
            raise StatisticsError("Empty")
        m = Statistics.mean(values)
        return sum((x - m) ** 2 for x in values) / len(values)

    @staticmethod
    def std_dev(values: List[float]) -> float:
        """
        This function calculates the standard deviation of a list of numbers.
        It is derived from the variance and shows how much values vary.
        """
        return math.sqrt(Statistics.variance(values))

    @staticmethod
    def minimum(values: List[float]) -> float:
        """
        This function returns the smallest value in a list.
        It is useful for basic data inspection and validation.
        """
        if not values:
            raise StatisticsError("Empty")
        return min(values)

    @staticmethod
    def maximum(values: List[float]) -> float:
        """
        This function returns the largest value in a list.
        It helps identify the range of values in a dataset.
        """
        if not values:
            raise StatisticsError("Empty")
        return max(values)

    @staticmethod
    def mode(values: List[float]):
        """
        This function returns the most frequently occurring value in a list.
        It is used to identify common patterns in numerical data.
        """
        if not values:
            raise StatisticsError("Empty")
        counts = Counter(values)
        return counts.most_common(1)[0][0]
