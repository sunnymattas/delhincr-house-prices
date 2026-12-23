from matplotlib import pyplot as plt

def plot(values):
    plt.figure(figsize=(10, 5))

    plt.plot(values)

    plt.xlabel("Iterations")

    plt.ylabel("Cost (J)")

    plt.title("Cost vs Gradient Descent Iterations")

    plt.grid(True)
