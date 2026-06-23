import matplotlib.pyplot as plt

labels = ['Negative','Neutral','Positive']

f1 = [0.84,0.61,0.31]

plt.bar(labels,f1)

plt.xlabel("Sentiment Class")
plt.ylabel("F1 Score")
plt.title("Performance by Sentiment Class")

plt.show()
