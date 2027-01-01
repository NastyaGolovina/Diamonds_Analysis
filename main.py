# Diamonds ML Project - interactive text-based menu

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB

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
# how many rows each preprocessing step removed, for the summary when a step is chosen again
zero_rows_removed = 0
outliers_removed = 0
duplicates_removed = 0
# the encoded dataset with only the selected columns; None until feature engineering is done
diamonds_selected = None
# training and testing sets (80% / 20%); None until the data is split
X_train = X_test = None
Y_price_train = Y_price_test = None
Y_class_train = Y_class_test = None
# trained models; None until they are trained
lr = None
clf = None

DIMENSIONS = ['x', 'y', 'z']
NUMERIC_COLUMNS = ['carat', 'depth', 'table', 'price', 'x', 'y', 'z']
CATEGORICAL_COLUMNS = ['cut', 'color', 'clarity']
# the biggest weight accepted in Make prediction
MAX_CARAT = 100
# levels of the categorical columns, from worst to best
CUT_LEVELS = ['Fair', 'Good', 'Very Good', 'Premium', 'Ideal']
COLOR_LEVELS = ['J', 'I', 'H', 'G', 'F', 'E', 'D']
CLARITY_LEVELS = ['I1', 'SI2', 'SI1', 'VS2', 'VS1', 'VVS2', 'VVS1', 'IF']
# columns dropped in feature selection: x, y, z repeat carat, depth and table are not related to the price
DROPPED_FEATURES = ['x', 'y', 'z', 'depth', 'table']


# ================= Dataset =================

def load_dataset():
    """Option 1: load the dataset into the global variable and show the first 5 rows."""
    global diamonds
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


# ================= Data exploration =================

def basic_statistics():
    """Exploration 1: summary, correlation, covariance, mean price by category and skewness."""
    if not is_dataset_loaded():
        return
    print("Rows and columns:", diamonds.shape)
    print("\nSummary of the numerical columns:")
    print(diamonds[NUMERIC_COLUMNS].describe().round(2))
    print("\nCorrelation:")
    print(diamonds[NUMERIC_COLUMNS].corr().round(2))
    print("\nCovariance:")
    print(diamonds[NUMERIC_COLUMNS].cov().round(2))
    for column in CATEGORICAL_COLUMNS:
        print("\nMean price and carat by " + column + ":")
        print(diamonds.groupby(column)[['price', 'carat']].mean().round(2))
    print("\nMean price:", round(diamonds['price'].mean(), 2), "$")
    print("Median price:", diamonds['price'].median(), "$")
    print("Skewness of price:", round(diamonds['price'].skew(), 2))
    print("\nConclusions:")
    print("- Carat has the strongest correlation with the price (0.92).")
    print("- The mean price is above the median and the skewness is positive: a few expensive diamonds pull the mean up.")
    print("- Ideal diamonds are cheaper on average than Fair ones, because they are smaller.")


def show_histograms():
    """Visualization 1: histograms of price and carat."""
    if not is_dataset_loaded():
        return
    print("Most diamonds are small and cheap; a few expensive ones make a long tail to the right.")
    show_plot_image('histogram_price.png')
    show_plot_image('histogram_carat.png')


def show_boxplots():
    """Visualization 2: boxplots of price by cut, color and clarity."""
    if not is_dataset_loaded():
        return
    print("Every category has many expensive diamonds above the whiskers.")
    show_plot_image('boxplot_cut.png')
    show_plot_image('boxplot_color.png')
    show_plot_image('boxplot_clarity.png')


def show_correlation_matrix():
    """Visualization 3: heatmap of the correlation between the numerical columns."""
    if not is_dataset_loaded():
        return
    print("Carat has the strongest correlation with the price (0.92).")
    show_plot_image('correlation_matrix.png')


def show_bar_cut_price():
    """Visualization 4: mean price by cut."""
    if not is_dataset_loaded():
        return
    print("Ideal diamonds have the lowest mean price, because they are smaller on average.")
    show_plot_image('bar_cut_price.png')


def show_scatter_carat_price():
    """Visualization 5: scatter plot of carat and price."""
    if not is_dataset_loaded():
        return
    print("The price rises with carat, in a curve, and varies more for heavier diamonds.")
    show_plot_image('scatter_carat_price.png')


def show_pie_clarity():
    """Visualization 6: share of diamonds in each clarity level."""
    if not is_dataset_loaded():
        return
    print("SI1 and VS2 are the most common clarity levels; I1 and IF are the rarest.")
    show_plot_image('pie_clarity.png')


def show_bar_color_price():
    """Visualization 7: mean price by color."""
    if not is_dataset_loaded():
        return
    print("Color J (the worst) has the highest mean price, because these diamonds are heavier on average.")
    show_plot_image('bar_color_price.png')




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
              "Please choose 3 -- Data preprocessing -> 2 - Other preprocessing first.")
        return False
    return True


def is_encoding_done():
    """Check that the categorical columns are encoded; if not, tell the user which option to choose."""
    if diamonds_encoded is None:
        print("Cannot run this option: the data is not encoded yet. "
              "Please choose 3 -- Data preprocessing -> 3 - Encoding first.")
        return False
    return True


def handle_missing_values():
    """Preprocessing 1: find missing values (NaN and impossible zeros) and remove those rows."""
    global diamonds, missing_values_done, zero_rows_removed
    if not is_dataset_loaded():
        return
    if missing_values_done:
        print("Missing values are already handled:")
        print("- no NaN values in the dataset")
        print("- removed", zero_rows_removed, "rows with a zero in x, y or z (impossible size)")
        print("Dataset now:", diamonds.shape[0], "rows,", diamonds.shape[1], "columns")
        return

    print("NaN values in the dataset:", diamonds.isnull().sum().sum())

    print("\nZero or negative values in each numerical column:")
    print((diamonds[NUMERIC_COLUMNS] <= 0).sum())

    zero_rows = diamonds[(diamonds[DIMENSIONS] == 0).any(axis=1)]
    print("\nRows removed (at least one of x, y, z is 0):", len(zero_rows))
    print(zero_rows)

    diamonds[DIMENSIONS] = diamonds[DIMENSIONS].replace(0, float("nan"))
    diamonds = diamonds.dropna().reset_index(drop=True)
    zero_rows_removed = len(zero_rows)
    missing_values_done = True

    print("\nWhy removed: a diamond cannot have a size of 0 mm, so these values are missing.")
    print("These rows are only 0.04% of the data, and the median size (~0.7 carat stone)")
    print("does not fit these stones (up to 2.8 carats), so we remove them instead of using the median.")
    print("\nDataset now:", diamonds.shape[0], "rows,", diamonds.shape[1], "columns")


def other_preprocessing():
    """Preprocessing 2: drop the ID column, remove outliers in dimensions and duplicate rows."""
    global diamonds, other_preprocessing_done, outliers_removed, duplicates_removed
    if not is_dataset_loaded():
        return
    if other_preprocessing_done:
        print("Other preprocessing is already done:")
        print("- dropped the ID column 'Unnamed: 0'")
        print("- removed", outliers_removed, "outliers (a dimension over 20 mm)")
        print("- removed", duplicates_removed, "duplicate rows")
        print("Dataset now:", diamonds.shape[0], "rows,", diamonds.shape[1], "columns")
        return

    if 'Unnamed: 0' in diamonds.columns:
        diamonds = diamonds.drop(columns='Unnamed: 0')
        print("Dropped the ID column 'Unnamed: 0' (row number with no information).")

    outliers = diamonds[(diamonds[DIMENSIONS] > 20).any(axis=1)]
    print("\nOutliers removed (a dimension over 20 mm):", len(outliers))
    print(outliers)
    print("Why removed: data entry errors, not big diamonds - the heaviest stone (5.01 carat)")
    print("is only 10.74 x 10.54 x 6.98 mm.")
    diamonds = diamonds.drop(outliers.index).reset_index(drop=True)
    outliers_removed = len(outliers)

    duplicates_removed = diamonds.duplicated().sum()
    diamonds = diamonds.drop_duplicates().reset_index(drop=True)
    print("\nDuplicate rows removed:", duplicates_removed)
    print("Why removed: identical in all 10 values, most likely the same record entered twice;")
    print("otherwise the same diamond could be in both the training and the testing set.")

    other_preprocessing_done = True
    print("\nDataset now:", diamonds.shape[0], "rows,", diamonds.shape[1], "columns")


def encode_categories():
    """Preprocessing 3: one-hot encoding of cut, color and clarity (the last preprocessing step)."""
    global diamonds_encoded
    if not is_dataset_loaded():
        return
    if not is_missing_values_done():
        return
    if not is_other_preprocessing_done():
        return
    if diamonds_encoded is not None:
        print("The data is already encoded.")
        print(diamonds_encoded.head())
        return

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

    price_median = diamonds['price'].median()
    diamonds['price_class'] = (diamonds['price'] > price_median).astype(int)
    diamonds_encoded['price_class'] = (diamonds_encoded['price'] > price_median).astype(int)
    print("Added column: price_class (1 if the price is above the median", price_median, "else 0)")
    print("Share of each class in %:")
    print((diamonds['price_class'].value_counts(normalize=True) * 100).round(1))

    corr_cols = ['carat', 'depth', 'table', 'x', 'y', 'z', 'price']
    correlation = diamonds[corr_cols].corr()
    print("\nCorrelation with the price:")
    print(correlation['price'].drop('price').sort_values(ascending=False).round(3))

    show_plot_image('correlation_matrix_heatmap.png')

    show_plot_image('pair_plot.png')

    diamonds_selected = diamonds_encoded.drop(columns=DROPPED_FEATURES)
    print("\nDropped columns:", DROPPED_FEATURES)
    print("Why dropped: x, y, z repeat carat (about 0.98), depth and table are almost unrelated to the price.")
    print("\nSelected columns:", list(diamonds_selected.columns))
    print("Dataset for the models:", diamonds_selected.shape[0], "rows,", diamonds_selected.shape[1], "columns")


# ================= Train model =================

def is_split_done():
    """Check that the data is split into training and testing sets (no message)."""
    return X_train is not None


def split_data():
    """Split the selected data into training (80%) and testing (20%) sets, the same split for both models."""
    global X_train, X_test, Y_price_train, Y_price_test, Y_class_train, Y_class_test
    if not is_feature_engineering_done():
        return
    X = diamonds_selected.drop(columns=['price', 'price_class'])
    Y_price = diamonds_selected['price']
    Y_class = diamonds_selected['price_class']
    X_train, X_test, Y_price_train, Y_price_test, Y_class_train, Y_class_test = train_test_split(
        X, Y_price, Y_class, test_size=0.2, random_state=42)


def show_split():
    """Show the size of the training and testing sets (the same split for both models)."""
    print("Data split into training (" + str(len(X_train)) + " rows) and testing ("
          + str(len(X_test)) + " rows) sets, 80% / 20%.")


def is_linear_regression_trained():
    """Check that Linear Regression is trained; if not, tell the user which option to choose."""
    if lr is None:
        print("Cannot run this option: Linear Regression is not trained yet. "
              "Please choose 5 -- Train model -> 1 - Linear Regression first.")
        return False
    return True


def is_naive_bayes_trained():
    """Check that Naive Bayes is trained; if not, tell the user which option to choose."""
    if clf is None:
        print("Cannot run this option: Naive Bayes is not trained yet. "
              "Please choose 5 -- Train model -> 2 - Naive Bayes first.")
        return False
    return True


def train_linear_regression():
    """Train model 1: Linear Regression predicts the price."""
    global lr
    if not is_feature_engineering_done():
        return
    if lr is not None:
        print("Linear Regression is already trained.")
        return
    if not is_split_done():
        split_data()
    show_split()
    lr = LinearRegression().fit(X_train, Y_price_train)
    print("Linear Regression trained on", len(X_train), "diamonds to predict the price.")


def train_naive_bayes():
    """Train model 2: Naive Bayes predicts price_class (0 = cheap, 1 = expensive)."""
    global clf
    if not is_feature_engineering_done():
        return
    if clf is not None:
        print("Naive Bayes is already trained.")
        return
    if not is_split_done():
        split_data()
    show_split()
    clf = GaussianNB().fit(X_train, Y_class_train)
    print("Naive Bayes trained on", len(X_train), "diamonds to predict the class (cheap / expensive).")


# ================= Evaluate model =================

def evaluate_linear_regression():
    """Evaluation 1: MAE, RMSE and R2 of Linear Regression on the test set."""
    if not is_linear_regression_trained():
        return
    predictions = lr.predict(X_test)
    mae = mean_absolute_error(Y_price_test, predictions)
    rmse = np.sqrt(mean_squared_error(Y_price_test, predictions))
    r2 = r2_score(Y_price_test, predictions)
    print("Linear Regression (test set)")
    print("MAE: ", round(mae, 2), "$")
    print("RMSE:", round(rmse, 2), "$")
    print("R2:  ", round(r2, 3))
    print("\nConclusions:")
    print("- MAE: on average the predicted price is wrong by this amount.")
    print("- RMSE is higher than MAE, so there are some big errors, mostly for expensive diamonds.")
    print("- R2: the share of the price variation explained by the model (1 is perfect).")


def evaluate_naive_bayes():
    """Evaluation 2: accuracy, classification report and confusion matrix of Naive Bayes on the test set."""
    if not is_naive_bayes_trained():
        return
    predictions = clf.predict(X_test)
    print("Naive Bayes (test set)")
    print("Accuracy:", round(accuracy_score(Y_class_test, predictions), 3))
    print("\nClassification report:")
    print(classification_report(Y_class_test, predictions, target_names=['cheap', 'expensive']))
    print("Confusion matrix (rows = real class, columns = predicted class):")
    print(pd.DataFrame(confusion_matrix(Y_class_test, predictions),
                       index=['real cheap', 'real expensive'],
                       columns=['predicted cheap', 'predicted expensive']))
    print("\nConclusions:")
    print("- The two classes have the same size, so random guessing would give about 0.5 accuracy.")
    print("- The model finds expensive diamonds a little better than cheap ones (higher recall).")


# ================= Make prediction =================

def input_carat():
    """Ask for the weight until it is a positive number not bigger than MAX_CARAT."""
    while True:
        text = input("Carat: ").replace(',', '.')
        try:
            carat = float(text)
        except ValueError:
            print("Invalid value: please enter a number, e.g. 0.7")
            continue
        if 0 < carat <= MAX_CARAT:
            return carat
        print("Invalid value: the carat must be above 0 and not more than", MAX_CARAT)


def input_category(name, levels):
    """Show the levels as a numbered list and ask for a number until it is valid; return the chosen level."""
    print("\n" + name + " (from worst to best):")
    for number, level in enumerate(levels, start=1):
        print(number, "-", level)
    while True:
        choice = input_int("Choose " + name + " (1 - " + str(len(levels)) + "): ")
        if 1 <= choice <= len(levels):
            return levels[choice - 1]
        print("Invalid option: please enter a number from 1 to", len(levels))


def input_diamond():
    """Ask for the parameters of a new diamond; return them as a one-row table with the same columns as X_train."""
    print("\nEnter the parameters of the diamond.")
    carat = input_carat()
    cut = input_category("cut", CUT_LEVELS)
    color = input_category("color", COLOR_LEVELS)
    clarity = input_category("clarity", CLARITY_LEVELS)
    print("\nDiamond:", carat, "carat,", cut + ",", "color", color + ",", "clarity", clarity)
    new_diamond = pd.DataFrame({'carat': [carat], 'cut': [cut], 'color': [color], 'clarity': [clarity]})
    new_X = pd.get_dummies(new_diamond, columns=CATEGORICAL_COLUMNS, dtype=int)
    return new_X.reindex(columns=X_train.columns, fill_value=0)


def predict_price(new_X):
    """Prediction 1: the price of the new diamond from Linear Regression."""
    if not is_linear_regression_trained():
        return
    price = lr.predict(new_X)[0]
    print("Linear Regression: predicted price is", round(price), "$")


def predict_class(new_X):
    """Prediction 2: cheap / expensive and the probability of expensive from Naive Bayes."""
    if not is_naive_bayes_trained():
        return
    price_class = clf.predict(new_X)[0]
    probability = clf.predict_proba(new_X)[0][1]
    label = 'expensive' if price_class == 1 else 'cheap'
    print("Naive Bayes:", label, "(probability of expensive:", str(round(probability, 3)) + ")")


# ================= Visualize results =================

def show_actual_vs_predicted():
    """Result chart 1: real prices of the test set against the prices predicted by Linear Regression."""
    if not is_linear_regression_trained():
        return
    print("Actual vs predicted price (Linear Regression, test set)")
    print("- Each point is one diamond. The red line is a perfect prediction.")
    print("- Most points are close to the line, so the model follows the general trend.")
    print("- For expensive diamonds the points are more spread out, and many prices are predicted too low.")
    print("- Some of the cheapest diamonds get a price below 0, which is not possible in real life.")
    show_plot_image('actual_vs_predicted.png')


def show_residuals_vs_predicted():
    """Result chart 2: errors of Linear Regression against the predicted prices."""
    if not is_linear_regression_trained():
        return
    print("Residuals vs predicted price (Linear Regression, test set)")
    print("- Residual = real price - predicted price. The red line means no error.")
    print("- The errors get bigger for expensive diamonds.")
    print("- The points form a curve, not an even band around 0: the price does not grow in a straight line with carat.")
    show_plot_image('residuals_vs_predicted.png')


def show_residuals_histogram():
    """Result chart 3: how often each size of error happens in Linear Regression."""
    if not is_linear_regression_trained():
        return
    print("Histogram of residuals (Linear Regression, test set)")
    print("- Most errors are close to 0.")
    print("- The histogram is not symmetric: there are more big positive errors (price predicted too low),")
    print("  but the few biggest errors are negative (price predicted much too high).")
    show_plot_image('residuals_histogram.png')


def show_confusion_matrix():
    """Result chart 4: right and wrong classes predicted by Naive Bayes."""
    if not is_naive_bayes_trained():
        return
    print("Confusion matrix (Naive Bayes, test set)")
    print("- Rows are the real classes, columns are the predicted classes. The diagonal shows the right answers.")
    print("- The model gets about 86% of the diamonds right.")
    print("- 868 cheap diamonds were called expensive, and 622 expensive diamonds were called cheap.")
    show_plot_image('confusion_matrix.png')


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
    print("2 - Other preprocessing (ID column, outliers, duplicates)")
    print("3 - Encoding")
    print("0 - Back")


def show_train_model_menu():
    print("\n--- Train model ---")
    print("1 - Linear Regression")
    print("2 - Naive Bayes")
    print("0 - Back")


def show_evaluate_model_menu():
    print("\n--- Evaluate model ---")
    print("1 - Linear Regression")
    print("2 - Naive Bayes")
    print("0 - Back")


def show_make_prediction_menu():
    print("\n--- Make prediction ---")
    print("1 - Linear Regression (price)")
    print("2 - Naive Bayes (cheap / expensive)")
    print("0 - Back")


def show_visualize_results_menu():
    print("\n--- Visualize results ---")
    print("1 - Actual vs predicted price")
    print("2 - Residuals vs predicted price")
    print("3 - Histogram of residuals")
    print("4 - Confusion matrix")
    print("0 - Back")


# ================= Submenus =================

def visualizations_menu():
    show_visualizations_menu()
    command = input_int("Input option: ")
    while command != 0:
        match command:
            case 1:
                show_histograms()
            case 2:
                show_boxplots()
            case 3:
                show_correlation_matrix()
            case 4:
                show_bar_cut_price()
            case 5:
                show_scatter_carat_price()
            case 6:
                show_pie_clarity()
            case 7:
                show_bar_color_price()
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
                basic_statistics()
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
                other_preprocessing()
            case 3:
                encode_categories()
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
                train_linear_regression()
            case 2:
                train_naive_bayes()
            case _:
                print("Invalid option")
        show_train_model_menu()
        command = input_int("Input option: ")


def evaluate_model_menu():
    show_evaluate_model_menu()
    command = input_int("Input option: ")
    while command != 0:
        match command:
            case 1:
                evaluate_linear_regression()
            case 2:
                evaluate_naive_bayes()
            case _:
                print("Invalid option")
        show_evaluate_model_menu()
        command = input_int("Input option: ")


def make_prediction_menu():
    if lr is None and clf is None:
        print("Cannot run this option: no model is trained yet. Please choose 5 -- Train model first.")
        return
    new_X = input_diamond()
    show_make_prediction_menu()
    command = input_int("Input option: ")
    while command != 0:
        match command:
            case 1:
                predict_price(new_X)
            case 2:
                predict_class(new_X)
            case _:
                print("Invalid option")
        show_make_prediction_menu()
        command = input_int("Input option: ")


def visualize_results_menu():
    show_visualize_results_menu()
    command = input_int("Input option: ")
    while command != 0:
        match command:
            case 1:
                show_actual_vs_predicted()
            case 2:
                show_residuals_vs_predicted()
            case 3:
                show_residuals_histogram()
            case 4:
                show_confusion_matrix()
            case _:
                print("Invalid option")
        show_visualize_results_menu()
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
                evaluate_model_menu()
            case 7:
                make_prediction_menu()
            case 8:
                visualize_results_menu()
            case _:
                print("Invalid command")
        show_main_menu()
        command = input_int("Input command: ")
    print("Goodbye!")


if __name__ == "__main__":
    main()
