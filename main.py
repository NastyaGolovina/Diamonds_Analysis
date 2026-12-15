# Diamonds ML Project - interactive text-based menu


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
                print("Missing values")
            case 2:
                print("Encoding")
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
                print("Load dataset")
            case 2:
                data_exploration_menu()
            case 3:
                data_preprocessing_menu()
            case 4:
                print("Feature engineering & selection")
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
