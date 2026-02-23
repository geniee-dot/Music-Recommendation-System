import pandas as pd
from typing import Dict, List


class DatasetLoaderError(Exception):
    """
    Custom exception for dataset loading and parsing errors.
    """
    pass


class LoadDatasetModule:
    """
    Loads and parses the music dataset from a CSV file.
 The dataset is stored in memory as a nested dictionary:
    {
        artist_name: {
            track_name: [feature_1, feature_2, ..., feature_n]
        }
    }
    """

    FEATURES = [
        "acousticness",
        "danceability",
        "energy",
        "liveness",
        "loudness",
        "speechiness",
        "tempo",
        "valence",
        "popularity"
    ]

    def __init__(self, csv_path: str):
        """
        Initialise the loader and immediately load the dataset.
        """
        self.csv_path = csv_path
        self.artist_music: Dict[str, Dict[str, List[float]]] = {}
        self._load_dataset()

    def _load_dataset(self) -> None:
        """
        Load the CSV file, clean the data, and populate the artist_music dictionary.
        """
        try:
            df = pd.read_csv(self.csv_path)
        except FileNotFoundError:
            raise DatasetLoaderError(f"Dataset file not found: {self.csv_path}")
        except Exception as e:
            raise DatasetLoaderError(f"Failed to load dataset: {e}")

        required_columns = {"artists", "name", "id"}
        if not required_columns.issubset(df.columns):
            raise DatasetLoaderError(
                f"Dataset must contain columns: {required_columns}"
            )

        # Keep only available numeric features
        available_features = [f for f in self.FEATURES if f in df.columns]

        # Clean numeric values
        for feature in available_features:
            df[feature] = pd.to_numeric(df[feature], errors="coerce").fillna(0.0)

        # Iterate through dataset rows
        for _, row in df.iterrows():
            artist_field = str(row["artists"])
            track_name = str(row["name"]).strip()

            # Extract primary artist
            artist_name = artist_field.strip("[]").replace("'", "").split(",")[0].strip()

            # Build feature vector
            feature_vector = [float(row[f]) for f in available_features]

            if artist_name not in self.artist_music:
                self.artist_music[artist_name] = {}

            # Ensure track name uniqueness per artist
            if track_name in self.artist_music[artist_name]:
                track_name = f"{track_name}_{row['id']}"

            self.artist_music[artist_name][track_name] = feature_vector

    def get_artist_music(self) -> Dict[str, Dict[str, List[float]]]:
        """
        Return the complete artist-music dictionary.
        """
        return self.artist_music

    def get_artist_list(self) -> List[str]:
        """
        Return a list of all artists in the dataset.
        """
        return list(self.artist_music.keys())

    def get_tracks_for_artist(self, artist_name: str) -> Dict[str, List[float]]:
        """
        Return all tracks and feature vectors for a given artist.
        """
        if artist_name not in self.artist_music:
            raise DatasetLoaderError(f"Artist not found: {artist_name}")

        return self.artist_music[artist_name]
