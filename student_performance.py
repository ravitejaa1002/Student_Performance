import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

# Load dataset
df = pd.read_csv('student_scores.csv')

# Visualize
plt.scatter(df['Hours'], df['Score'])
plt.title('Study Hours vs Score')
plt.xlabel('Hours Studied')
plt.ylabel('Score')
plt.show()

# Train model
X = df[['Hours']]
y = df['Score']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)
print('Predicted scores:', y_pred)
print('Mean Absolute Error:', mean_absolute_error(y_test, y_pred))

# Try custom input
hours = [[7]]
predicted_score = model.predict(hours)
print(f'Predicted Score for studying 7 hours: {predicted_score[0]:.2f}')
