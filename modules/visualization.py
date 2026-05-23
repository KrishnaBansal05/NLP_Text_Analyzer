import matplotlib.pyplot as plt

def plot_bar(data, title="Frequency"):
    words = [str(x[0]) for x in data]
    counts = [x[1] for x in data]

    plt.figure()
    plt.bar(words, counts)
    plt.title(title)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()