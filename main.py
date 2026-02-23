import tkinter as tk
from load_dataset_module import LoadDatasetModule
from similarity_module import SimilarityEngine
from user_interface_module import RecommendationUI


def main(csv_path="data.csv"):
    """
    This function is the entry point of the application.
    It loads the dataset, initialises the similarity engine,
    sets up the graphical user interface, and starts the app.
    """
    loader = LoadDatasetModule(csv_path)
    engine = SimilarityEngine(loader)

    root = tk.Tk()
    ui = RecommendationUI(root, loader, engine)
    root.mainloop()


if __name__ == "__main__":
    """
    This block ensures the application only runs when this
    file is executed directly and not when it is imported
    by another module.
    """
    main()
