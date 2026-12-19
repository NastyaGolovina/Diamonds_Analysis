# Diamonds ML Project - interactive text-based menu

import os

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

# show all columns of a table in the console instead of hiding some with "..."
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)

# path to the CSV next to this script, so it works from any folder
DATASET_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "diamonds.csv")
# folder with the saved charts (made from the same data as in the notebook)
PLOTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plots")

# the dataset, shared by all options; None until option 1 is chosen
diamonds = None
# the dataset after one-hot encoding; None until encoding is done
diamonds_encoded = None
# which preprocessing steps are already done
missing_values_done = False
other_preprocessing_done = False
# the encoded dataset with only the selected columns; None until feature engineering is done
diamonds_selected = None

DIMENSIONS = ['x', 'y', 'z']
NUMERIC_COLUMNS = ['carat', 'depth', 'table', 'price', 'x', 'y', 'z']
CATEGORICAL_COLUMNS = ['cut', 'color', 'clarity']
# columns dropped in feature selection: x, y, z repeat carat, depth and table are not related to the price
DROPPED_FEATURES = ['x', 'y', 'z', 'depth', 'table']


# ================= Dataset =================

def load_dataset():
    """Option 1: load the dataset into the global variable and show the first 5 rows."""
    global diamonds
    # the dataset can be loaded only once, so the preprocessing already done is not lost
    if diamonds is not None:
        print("The dataset is already loaded and cannot be loaded a second time.")
        print(diamonds.head())
        return
    diamonds = pd.read_csv(DATASET_PATH)
    print("Dataset loaded:", diamonds.shape[0], "rows,", diamonds.shape[1], "columns")
    print(diamonds.head())


def is_dataset_loaded():
    """Check that the dataset is loaded; if not, tell the user to choose option 1.

    Use at the start of other options:
        if not is_dataset_loaded():
            return
    """
    if diamonds is None:
        print("Cannot run this option: the dataset is not loaded. Please choose 1 -- Load dataset first.")
        return False
    return True


# ================= Data preprocessing =================

def is_missing_values_done():
    """Check that missing values are handled; if not, tell the user which option to choose."""
    if not missing_values_done:
        print("Cannot run this option: missing values are not handled yet. "
              "Please choose 3 -- Data preprocessing -> 1 - Missing values first.")
        return False
    return True


def is_other_preprocessing_done():
    """Check that the ID column, outliers and duplicates are removed; if not, tell the user which option to choose."""
    if not other_preprocessing_done:
        print("Cannot run this option: other preprocessing is not done yet. "
              "Please choose 3 -- Data preprocessing -> 3 - Other preprocessing first.")
        return False
    return True


def is_encoding_done():
    """Check that the categorical columns are encoded; if not, tell the user which option to choose."""
    if diamonds_encoded is None:
        print("Cannot run this option: the data is not encoded yet. "
              "Please choose 3 -- Data preprocessing -> 2 - Encoding first.")
        return False
    return True


def handle_missing_values():
    """Preprocessing 1: find missing values (NaN and impossible zeros) and remove those rows."""
    global diamonds, missing_values_done
    if not is_dataset_loaded():
        return
    if missing_values_done:
        print("Missing values are already handled.")
        return

    print("NaN values in the dataset:", diamonds.isnull().sum().sum())

    # A diamond cannot have a weight, percentage, price or size of 0 (or below),
    # so zeros in the numerical columns are missing values in disguise.
    print("\nZero or negative values in each numerical column:")
    print((diamonds[NUMERIC_COLUMNS] <= 0).sum())

    zero_rows = diamonds[(diamonds[DIMENSIONS] == 0).any(axis=1)]
    print("\nRows removed (at least one of x, y, z is 0):", len(zero_rows))
    print(zero_rows)

    # treat zeros as missing values (NaN) and drop those rows
    diamonds[DIMENSIONS] = diamonds[DIMENSIONS].replace(0, float("nan"))
    diamonds = diamonds.dropna().reset_index(drop=True)
    missing_values_done = True

    # Conclusion: only x, y and z have zeros (20 rows, 0.04% of the data).
    # We removed these rows instead of filling them with the median: they are too few to matter,
    # and the median size (~5.7 x 5.7 x 3.5 mm, a ~0.7 carat stone) does not fit these stones
    # (up to 2.8 carats), so it would break the link between size and price.
    print("\nWhy removed: a diamond cannot have a size of 0 mm, so these values are missing.")
    print("These rows are only 0.04% of the data, and the median size (~0.7 carat stone)")
    print("does not fit these stones (up to 2.8 carats), so we remove them instead of using the median.")
    print("\nDataset now:", diamonds.shape[0], "rows,", diamonds.shape[1], "columns")


def other_preprocessing():
    """Preprocessing 3: drop the ID column, remove outliers in dimensions and duplicate rows."""
    global diamonds, other_preprocessing_done
    if not is_dataset_loaded():
        return
    if other_preprocessing_done:
        print("Other preprocessing is already done.")
        return

    # Unnamed: 0 is only the row number from the CSV; it carries no information
    # and would hide duplicates, because every row has a different number.
    if 'Unnamed: 0' in diamonds.columns:
        diamonds = diamonds.drop(columns='Unnamed: 0')
        print("Dropped the ID column 'Unnamed: 0' (row number with no information).")

    # Conclusion: dimensions over 20 mm are data entry errors, not big diamonds:
    # the heaviest stone (5.01 carat) is only 10.74 x 10.54 x 6.98 mm,
    # y = 58.9 is a copy of depth, and 31.8 is most likely 3.18 with a misplaced decimal point.
    outliers = diamonds[(diamonds[DIMENSIONS] > 20).any(axis=1)]
    print("\nOutliers removed (a dimension over 20 mm):", len(outliers))
    print(outliers)
    print("Why removed: data entry errors, not big diamonds - the heaviest stone (5.01 carat)")
    print("is only 10.74 x 10.54 x 6.98 mm.")
    diamonds = diamonds.drop(outliers.index).reset_index(drop=True)

    # Conclusion: rows identical in all 10 values (sizes to 0.01 mm and price) are most likely
    # the same record entered twice; we remove them so the same diamond cannot be in train and test.
    duplicates_count = diamonds.duplicated().sum()
    diamonds = diamonds.drop_duplicates().reset_index(drop=True)
    print("\nDuplicate rows removed:", duplicates_count)
    print("Why removed: identical in all 10 values, most likely the same record entered twice;")
    print("otherwise the same diamond could be in both the training and the testing set.")

    other_preprocessing_done = True
    print("\nDataset now:", diamonds.shape[0], "rows,", diamonds.shape[1], "columns")


def encode_categories():
    """Preprocessing 2: one-hot encoding of cut, color and clarity (the last preprocessing step)."""
    global diamonds_encoded
    if not is_dataset_loaded():
        return
    # encoding is the last step: it must be done on the cleaned data
    if not is_missing_values_done():
        return
    if not is_other_preprocessing_done():
        return
    if diamonds_encoded is not None:
        print("The data is already encoded.")
        print(diamonds_encoded.head())
        return

    # one 0/1 column for each level: 5 for cut, 7 for color, 8 for clarity
    diamonds_encoded = pd.get_dummies(diamonds, columns=CATEGORICAL_COLUMNS, dtype=int)
    print("One-hot encoding done:", diamonds_encoded.shape[0], "rows,", diamonds_encoded.shape[1], "columns")
    print(diamonds_encoded.head())


# ================= Charts =================

def show_plot_image(file_name):
    """Open a saved chart from the plots folder in a window."""
    path = os.path.join(PLOTS_DIR, file_name)
    if not os.path.exists(path):
        print("Cannot show the chart: file not found:", path)
        return
    image = plt.imread(path)
    height, width = image.shape[:2]
    plt.figure(figsize=(width / 100, height / 100))
    plt.imshow(image)
    plt.axis('off')
    plt.tight_layout()
    plt.show()


# ================= Feature engineering & selection =================

def is_feature_engineering_done():
    """Check that feature engineering & selection is done; if not, tell the user which option to choose."""
    if diamonds_selected is None:
        print("Cannot run this option: feature engineering & selection is not done yet. "
              "Please choose 4 -- Feature engineering & selection first.")
        return False
    return True


def feature_engineering():
    """Option 4: add price_class, show correlation and covariance, and keep only the selected columns."""
    global diamonds_selected
    # feature engineering works on the cleaned and encoded data
    if not is_dataset_loaded():
        return
    if not is_missing_values_done():
        return
    if not is_other_preprocessing_done():
        return
    if not is_encoding_done():
        return
    if diamonds_selected is not None:
        print("Feature engineering & selection is already done.")
        print("Selected columns:", list(diamonds_selected.columns))
        return

    # Engineered feature: price_class = 1 (expensive) if the price is above the median, else 0 (cheap).
    # The median gives two classes of the same size. price_class is the target for Naive Bayes,
    # it must not be used to predict the price (data leakage).
    price_median = diamonds['price'].median()
    diamonds['price_class'] = (diamonds['price'] > price_median).astype(int)
    diamonds_encoded['price_class'] = (diamonds_encoded['price'] > price_median).astype(int)
    print("Added column: price_class (1 if the price is above the median", price_median, "else 0)")
    print("Share of each class in %:")
    print((diamonds['price_class'].value_counts(normalize=True) * 100).round(1))

    # Correlation of the numerical features and the price
    corr_cols = ['carat', 'depth', 'table', 'x', 'y', 'z', 'price']
    correlation = diamonds[corr_cols].corr()
    print("\nCorrelation with the price:")
    print(correlation['price'].drop('price').sort_values(ascending=False).round(3))

    # Conclusion: carat (0.92) and x, y, z (0.88-0.89) are strongly correlated with the price,
    # and x, y, z repeat carat (about 0.98). depth (-0.01) and table (0.13) are almost unrelated to the price.
    show_plot_image('correlation_matrix_heatmap.png')

    # Pair plot: every pair of features, colored by price_class. x, y, z are left out because they repeat carat.
    # Conclusion: carat and price have a strong, roughly linear relationship, bending upwards for heavier stones,
    # so Linear Regression is a reasonable model; in depth and table the two classes overlap.
    show_plot_image('pair_plot.png')

    # Feature selection: keep carat and all one-hot columns, drop x, y, z (they repeat carat),
    # depth and table (no relation to the price). price and price_class stay as the targets.
    diamonds_selected = diamonds_encoded.drop(columns=DROPPED_FEATURES)
    print("\nDropped columns:", DROPPED_FEATURES)
    print("Why dropped: x, y, z repeat carat (about 0.98), depth and table are almost unrelated to the price.")
    print("\nSelected columns:", list(diamonds_selected.columns))
    print("Dataset for the models:", diamonds_selected.shape[0], "rows,", diamonds_selected.shape[1], "columns")


# ================= Helpers: show menus and read input =================

def input_int(prompt):
    """Read a whole number from the user; return -1 if the input is not a number."""
    try:
        return int(input(prompt))
    except ValueError:
        return -1


def show_main_menu():
    print("\n===== Diamonds ML Project =====")
    print("1 -- Load dataset")
    print("2 -- Data exploration")
    print("3 -- Data preprocessing")
    print("4 -- Feature engineering & selection")
    print("5 -- Train model")
    print("6 -- Evaluate model")
    print("7 -- Make prediction")
    print("8 -- Visualize results")
    print("0 -- Exit")


def show_data_exploration_menu():
    print("\n--- Data exploration ---")
    print("1 - Basic statistics")
    print("2 - Visualizations")
    print("0 - Back")


def show_visualizations_menu():
    print("\n--- Visualizations ---")
    print("1 - Histograms")
    print("2 - Boxplots")
    print("3 - Correlation matrix")
    print("4 - Bar chart cut - price")
    print("5 - Scatter plot carat - price")
    print("6 - Pie chart clarity")
    print("7 - Bar chart color - price")
    print("0 - Back")


def show_data_preprocessing_menu():
    print("\n--- Data preprocessing ---")
    print("1 - Missing values")
    print("2 - Encoding")
    print("3 - Other preprocessing (ID column, outliers, duplicates)")
    print("0 - Back")


def show_train_model_menu():
    print("\n--- Train model ---")
    print("1 - Linear Regression")
    print("2 - Naive Bayes")
    print("0 - Back")


# ================= Submenus =================

def visualizations_menu():
    show_visualizations_menu()
    command = input_int("Input option: ")
    while command != 0:
        match command:
            case 1:
                print("Histograms")
            case 2:
                print("Boxplots")
            case 3:
                print("Correlation matrix")
            case 4:
                print("Bar chart cut - price")
            case 5:
                print("Scatter plot carat - price")
            case 6:
                print("Pie chart clarity")
            case 7:
                print("Bar chart color - price")
            case _:
                print("Invalid option")
        show_visualizations_menu()
        command = input_int("Input option: ")


def data_exploration_menu():
    show_data_exploration_menu()
    command = input_int("Input option: ")
    while command != 0:
        match command:
            case 1:
                print("Basic statistics")
            case 2:
                visualizations_menu()
            case _:
                print("Invalid option")
        show_data_exploration_menu()
        command = input_int("Input option: ")


def data_preprocessing_menu():
    show_data_preprocessing_menu()
    command = input_int("Input option: ")
    while command != 0:
        match command:
            case 1:
                handle_missing_values()
            case 2:
                encode_categories()
            case 3:
                other_preprocessing()
            case _:
                print("Invalid option")
        show_data_preprocessing_menu()
        command = input_int("Input option: ")


def train_model_menu():
    show_train_model_menu()
    command = input_int("Input option: ")
    while command != 0:
        match command:
            case 1:
                print("Linear Regression")
            case 2:
                print("Naive Bayes")
            case _:
                print("Invalid option")
        show_train_model_menu()
        command = input_int("Input option: ")


# ================= Main =================

def main():
    show_main_menu()
    command = input_int("Input command: ")
    while command != 0:
        match command:
            case 1:
                load_dataset()
            case 2:
                data_exploration_menu()
            case 3:
                data_preprocessing_menu()
            case 4:
                feature_engineering()
            case 5:
                train_model_menu()
            case 6:
                print("Evaluate model")
            case 7:
                print("Make prediction")
            case 8:
                print("Visualize results")
            case _:
                print("Invalid command")
        show_main_menu()
        command = input_int("Input command: ")
    print("Goodbye!")


if __name__ == "__main__":
    main()
