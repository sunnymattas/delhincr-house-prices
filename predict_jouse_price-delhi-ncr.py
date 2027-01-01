from training_data.training_data import load_data
from training_data.feature_scaling import scale
from algos.gradient_descent import run_gradient_descent
from models.linear_hypothesis_function import hypothesis
from plot.plot_values import plot
from model_accuracy import find_accuracy
from models.linear_regression import linear_regression
from algos.stochastic_gradient_descent import  stochastic_gradient_descent
from algos.decision_tree import run_decision_tree
from algos.k_fold_decision_tree import run_decision_tree_with_k_fold
from algos.decision_tree_grid_search import run_decision_tree_grid_search
from algos.random_forest import run_random_forest
from algos.gradiant_boost import run_gradient_boost
from algos.xg_boost import run_xg_boost

csv = "data/Delhi_house_prices.csv"


def run_linear_gradient_descent(features):
    x_train, x_test, y_train, y_test = load_data(csv, features, "price")
    x_train_scaled, x_test_scaled = scale(x_train, x_test)
    w, b, cost_history = run_gradient_descent(x_train_scaled, y_train, hypothesis)
    plot(cost_history)
    return find_accuracy(y_test, x_test_scaled, w, b, hypothesis)

def run_linear_regression (features):
    x_train, x_test, y_train, y_test = load_data(csv, features, "price")
    x_train_scaled, x_test_scaled = scale(x_train, x_test)
    return linear_regression(x = x_train_scaled, y = y_train, x_test =x_test_scaled, y_test =y_test)

def run_stochastic_gradient_descent (features):
    x_train, x_test, y_train, y_test = load_data(csv, features, "price")
    x_train_scaled, x_test_scaled = scale(x_train, x_test)
    return stochastic_gradient_descent(x = x_train_scaled, y = y_train, x_test =x_test_scaled, y_test =y_test)

def run_decision_tree_algo(features):
    x_train, x_test, y_train, y_test = load_data(csv, features, "price")
    return run_decision_tree(x = x_train, y = y_train, x_test =x_test, y_test =y_test)

def run_decision_tree_k_fold_algo(features):
    x_train, x_test, y_train, y_test = load_data(csv, features, "price")
    return run_decision_tree_with_k_fold(x = x_train, y = y_train, x_test =x_test, y_test =y_test)

def run_decision_tree_grid_search_algo(features):
    x_train, x_test, y_train, y_test = load_data(csv, features, "price")
    return run_decision_tree_grid_search(x = x_train, y = y_train, x_test =x_test, y_test =y_test)

def run_random_forest_algo(features):
    x_train, x_test, y_train, y_test = load_data(csv, features, "price")
    return run_random_forest(x = x_train, y = y_train, x_test =x_test, y_test =y_test)

def run_gradient_boost_algo(features):
    x_train, x_test, y_train, y_test = load_data(csv, features, "price")
    return run_gradient_boost(x = x_train, y = y_train, x_test =x_test, y_test =y_test)

def run_xg_boost_algo(features):
    x_train, x_test, y_train, y_test = load_data(csv, features, "price")
    return run_xg_boost(x = x_train, y = y_train, x_test =x_test, y_test =y_test)

print("running run_linear_gradient_descent")
mae_1, mse_1, rmse_1, r2_1 = run_linear_gradient_descent(["area", "Bedrooms"])

print("running run_linear_regression")
mae_2, mse_2, rmse_2, r2_2 = run_linear_gradient_descent(
    ["area", "Bedrooms", "latitude", "longitude", "Balcony", "parking",
     "Bathrooms", "Lift"])

print("running run_stochastic_gradient_descent")
mae_3, mse_3, rmse_3, r2_3 = run_linear_gradient_descent(
    ["area", "Bedrooms", "latitude", "longitude", "Balcony", "parking",
     "Bathrooms", "Lift", "Status", "neworold", "type_of_building",
     "Furnished_status"])
print("running run_linear_regression")
mae_4, mse_4, rmse_4, r2_4 = run_linear_regression(
    ["area", "Bedrooms", "latitude", "longitude", "Balcony", "parking",
     "Bathrooms", "Lift", "Status", "neworold", "type_of_building",
     "Furnished_status"])

print("running run_stochastic_gradient_descent")
mae_5, mse_5, rmse_5, r2_5 = run_stochastic_gradient_descent(
    ["area", "Bedrooms", "latitude", "longitude", "Balcony", "parking",
     "Bathrooms", "Lift", "Status", "neworold", "type_of_building",
     "Furnished_status"])

print("running run_decision_tree")
mae_6, mse_6, rmse_6, r2_6 =  run_decision_tree_algo(["area", "Bedrooms", "latitude", "longitude", "Balcony", "parking",
                                                      "Bathrooms", "Lift", "Status", "neworold", "type_of_building",
                                                      "Furnished_status"])
print("running run_decision_tree_with_k_fold")
mae_7, mse_7, rmse_7, r2_7 = run_decision_tree_k_fold_algo(
    ["area", "Bedrooms", "latitude", "longitude", "Balcony", "parking",
     "Bathrooms", "Lift", "Status", "neworold", "type_of_building",
     "Furnished_status"])

print("running run_decision_tree_grid_search")
mae_8, mse_8, rmse_8, r2_8 = run_decision_tree_grid_search_algo(
    ["area", "Bedrooms", "latitude", "longitude", "Balcony", "parking",
     "Bathrooms", "Lift", "Status", "neworold", "type_of_building",
     "Furnished_status"])

print("running run_random_forest")
mae_9, mse_9, rmse_9, r2_9 = run_random_forest_algo(
    ["area", "Bedrooms", "latitude", "longitude", "Balcony", "parking",
     "Bathrooms", "Lift", "Status", "neworold", "type_of_building",
     "Furnished_status"])

print("running run_gradient_boost")
mae_10, mse_10, rmse_10, r2_10 = run_gradient_boost_algo(
    ["area", "Bedrooms", "latitude", "longitude", "Balcony", "parking",
     "Bathrooms", "Lift", "Status", "neworold", "type_of_building",
     "Furnished_status"])

print("running run_xg_boost")
mae_11, mse_11, rmse_11, r2_11 = run_xg_boost_algo(
    ["area", "Bedrooms", "latitude", "longitude", "Balcony", "parking",
     "Bathrooms", "Lift", "Status", "neworold", "type_of_building",
     "Furnished_status"])

print("\n---------- MODEL EVALUATION RESULTS----------")
print(f"Two Features MAE: {mae_1:.4f}    MSE: {mse_1:.4f}    RMSE: {rmse_1:.4f}    R2 Score: {r2_1:.4f}")
print(f"Multiple Features MAE: {mae_2:.4f}    MSE: {mse_2:.4f}    RMSE: {rmse_2:.4f}  R2 Score: {r2_2:.4f} ")
print(
    f"Multiple Features with categorical data MAE: {mae_3:.4f}    MSE: {mse_3:.4f}    RMSE: {rmse_3:.4f}  R2 Score: {r2_3:.4f} ")

print(
    f"run_linear_regression MAE: {mae_4:.4f}    MSE: {mse_4:.4f}    RMSE: {rmse_4:.4f}  R2 Score: {r2_4:.4f} ")

print(
    f"run_stochastic_gradient_descent data MAE: {mae_5:.4f}    MSE: {mse_5:.4f}    RMSE: {rmse_5:.4f}  R2 Score: {r2_5:.4f} ")

print( f"run_decision_tree data MAE: {mae_6:.4f}    MSE: {mse_6:.4f}    RMSE: {rmse_6:.4f}  R2 Score: {r2_6:.4f} " )

print(
    f"run_decision_tree_with_k_fold data MAE: {mae_7:.4f}    MSE: {mse_7:.4f}    RMSE: {rmse_7:.4f}  R2 Score: {r2_7:.4f} ")

print(
    f"run_decision_tree_grid_search data MAE: {mae_8:.4f}    MSE: {mse_8:.4f}    RMSE: {rmse_8:.4f}  R2 Score: {r2_8:.4f} ")

print(
    f"run_random_forest data MAE: {mae_9:.4f}    MSE: {mse_9:.4f}    RMSE: {rmse_9:.4f}  R2 Score: {r2_9:.4f} ")

print(
    f"run_gradient_boost data MAE: {mae_10:.4f}    MSE: {mse_10:.4f}    RMSE: {rmse_10:.4f}  R2 Score: {r2_10:.4f} ")

print(
    f"run_xg_boost data MAE: {mae_11:.4f}    MSE: {mse_11:.4f}    RMSE: {rmse_11:.4f}  R2 Score: {r2_11:.4f} ")
# plt.show()
