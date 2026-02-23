import math
import random
import pandas as pd

from statistics_module import Statistics
from load_dataset_module import LoadDatasetModule


class SimilarityError(Exception):
    """
    This class is raised when a similarity computation fails maybe by
    invalid input, unsupported metrics, or data issues.
    """
    pass


class SimilarityEngine:
    def __init__(self, loader: LoadDatasetModule):
        """
        This function initialises the similarity engine.
        It receives the dataset loader and registers all
        supported similarity metrics in one place.
        """
        self.loader = loader

       
        self.metrics = {
            "euclidean": self._euclidean_similarity,
            "cosine": self._cosine_similarity,
            "pearson": self._pearson_similarity,
            "manhattan": self._manhattan_similarity,
        }

    def _to_float_vector(self, vector):
        """
        This function converts a feature vector into floats.
        It ensures all similarity calculations work with
        numeric values only and prevents type errors.
        """
        try:
            return [float(v) for v in vector]
        except Exception:
            raise SimilarityError(
                "Feature vector contains non-numeric values."
            )

    def _euclidean_similarity(self, v1, v2):
        """
        This function calculates similarity using Euclidean distance.
        The smaller the distance, the higher the similarity score.
        """
        dist = math.sqrt(sum((a - b) ** 2 for a, b in zip(v1, v2)))
        return 1 / (1 + dist)

    def _manhattan_similarity(self, v1, v2):
        """
        This function calculates similarity using Manhattan distance.
        It sums the absolute differences between feature values.
        """
        dist = sum(abs(a - b) for a, b in zip(v1, v2))
        return 1 / (1 + dist)

    def _cosine_similarity(self, v1, v2):
        """
        This function measures similarity based on the angle
        between two vectors, focusing on feature direction
        rather than magnitude.
        """
        dot = sum(a * b for a, b in zip(v1, v2))
        mag1 = math.sqrt(sum(a * a for a in v1))
        mag2 = math.sqrt(sum(b * b for b in v2))

        if mag1 == 0 or mag2 == 0:
            return 0.0

        return dot / (mag1 * mag2)

    def _pearson_similarity(self, v1, v2):
        """
        This function computes Pearson correlation similarity.
        It evaluates how strongly two feature vectors vary together.
        """
        if len(v1) < 2:
            return 0.0

        mean1 = Statistics.mean(v1)
        mean2 = Statistics.mean(v2)

        numerator = sum(
            (a - mean1) * (b - mean2) for a, b in zip(v1, v2)
        )
        denom1 = math.sqrt(sum((a - mean1) ** 2 for a in v1))
        denom2 = math.sqrt(sum((b - mean2) ** 2 for b in v2))

        if denom1 == 0 or denom2 == 0:
            return 0.0

        return numerator / (denom1 * denom2)

    def _build_artist_feature_dataframe(self):
        """
        This function creates a DataFrame where each row
        represents an artist and their average feature values.
        It is used for artist-to-artist similarity comparison.
        """
        rows = []

        for artist in self.loader.artist_music:
            avg_features = self.loader.get_artist_average_features(artist)
            avg_features = self._to_float_vector(avg_features)
            rows.append([artist] + avg_features)

        columns = ["artist"] + self.loader.feature_columns
        return pd.DataFrame(rows, columns=columns)

    def _get_artist_metric(self, metric):
        """
        This function validates and returns a similarity
        metric specifically for artist comparisons.
        """
        if metric == "manhattan":
            raise SimilarityError(
                "Manhattan distance is not allowed for artist similarity."
            )

        if metric not in self.metrics:
            raise SimilarityError("Invalid similarity metric.")

        return self.metrics[metric]



    def top_k_similar_artists(self, artist_name, metric="cosine", k=5):
        """
        This function finds the top k artists most similar
        to a given artist using the selected metric.
        """
        df = self._build_artist_feature_dataframe()

        if artist_name not in df["artist"].values:
            raise SimilarityError("Artist not found.")

        metric_func = self._get_artist_metric(metric)

        target_row = df[df["artist"] == artist_name].iloc[0]
        target_vector = self._to_float_vector(target_row[1:].values)

        results = []

        for _, row in df.iterrows():
            other_artist = row["artist"]

           
            if other_artist == artist_name:
                continue

            other_vector = self._to_float_vector(row[1:].values)
            score = metric_func(target_vector, other_vector)

  
            if score > 0.8:
                results.append((other_artist, score))

        results.sort(key=lambda x: x[1], reverse=True)
        return results[:k]



    def recommend_artists(self, artist_name, metric="cosine", n=10):
        """
        This function randomly recommends artists from
        a pool of highly similar artists.
        """
        similar_artists = self.top_k_similar_artists(
            artist_name, metric=metric, k=50
        )

        if not similar_artists:
            raise SimilarityError("No similar artists found.")

        return random.sample(
            similar_artists,
            min(n, len(similar_artists))
        )

  

    def similarity_between(self, id_type, a, b, metric):
        """
        This function computes similarity between two entities
        (artists or tracks) and is mainly used by the UI layer.
        """
        if metric not in self.metrics:
            raise SimilarityError("Invalid similarity metric.")

        metric_func = self.metrics[metric]

        if id_type == "artist":
            if metric == "manhattan":
                raise SimilarityError(
                    "Manhattan distance is not allowed for artist similarity."
                )

            v1 = self._to_float_vector(
                self.loader.get_artist_average_features(a)
            )
            v2 = self._to_float_vector(
                self.loader.get_artist_average_features(b)
            )

        elif id_type == "track_name":
            v1 = self._to_float_vector(
                self.loader.get_track_features_by_name(a)
            )
            v2 = self._to_float_vector(
                self.loader.get_track_features_by_name(b)
            )

        elif id_type == "track_id":
            v1 = self._to_float_vector(
                self.loader.get_track_features_by_id(a)
            )
            v2 = self._to_float_vector(
                self.loader.get_track_features_by_id(b)
            )

        else:
            raise SimilarityError("Invalid comparison type.")

        return metric_func(v1, v2)



    def top_k_similar_tracks(self, identifier, metric="cosine", k=5):
        """
        This function finds the top k tracks most similar
        to a given track using feature comparison.
        """
        if metric not in self.metrics:
            raise SimilarityError("Invalid similarity metric.")

        metric_func = self.metrics[metric]

        if "::" in identifier:
            target_vector = self.loader.get_track_features_by_name(identifier)
        else:
            target_vector = self.loader.get_track_features_by_id(identifier)

        target_vector = self._to_float_vector(target_vector)

        results = []

        for track_id, (artist, name, vector) in self.loader.track_id_map.items():
            vector = self._to_float_vector(vector)
            score = metric_func(target_vector, vector)
            results.append((artist, name, score))

        results.sort(key=lambda x: x[2], reverse=True)
        return results[:k]
