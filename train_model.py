import joblib
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
import numpy as np
import pandas as pd
np.random.seed(0)
dog_data = {
    'Weight (kg)': np.round(np.random.uniform(10, 50, 150), 2),
    'Height (cm)': np.round(np.random.uniform(20, 80, 150), 2),
    'Ear_Length (cm)': np.round(np.random.uniform(5, 10, 150), 2),
    'Tail_Length (cm)': np.round(np.random.uniform(15, 45, 150), 2),
    'Sound_Frequency (hz)': np.round(np.random.uniform(67, 45000, 150), 2),
    'Speed (mph)': np.round(np.random.uniform(15, 45, 150), 2),
    'Teeth_Count': np.random.randint(41, 42, 150),
    'Foot_Length': np.round(np.random.uniform(2.5, 4, 150), 2),
    'Hind_Leg_Length (cm)': np.round(np.random.uniform(33, 38, 150), 2)
}
cat_data = {
    'Weight (kg)': np.round(np.random.uniform(3.6, 11, 150), 2),
    'Height (cm)': np.round(np.random.uniform(20, 25, 150), 2),
    'Ear_Length (cm)': np.round(np.random.uniform(2.5, 10, 150), 2),
    'Tail_Length (cm)': np.round(np.random.uniform(20, 30, 150), 2),
    'Sound_Frequency (hz)': np.round(np.random.uniform(48, 85000, 150), 2),
    'Speed (mph)': np.round(np.random.uniform(20, 25, 150), 2),
    'Teeth_Count': np.random.randint(29, 30, 150),
    'Foot_Length': np.round(np.random.uniform(3.75, 5, 150), 2),
    'Hind_Leg_Length (cm)': np.round(np.random.uniform(18, 32, 150), 2)
}
rabbit_data = {
    'Weight (kg)': np.round(np.random.uniform(0.4, 11, 150), 2),
    'Height (cm)': np.round(np.random.uniform(20, 50, 150), 2),
    'Ear_Length (cm)': np.round(np.random.uniform(2, 15, 150), 2),
    'Tail_Length (cm)': np.round(np.random.uniform(4, 8, 150), 2),
    'Sound_Frequency (hz)': np.round(np.random.uniform(96, 49000, 150), 2),
    'Speed (mph)': np.round(np.random.uniform(25, 35, 150), 2),
    'Teeth_Count': np.random.randint(27, 28, 150),
    'Foot_Length': np.round(np.random.uniform(8.5, 10, 150), 2),
    'Hind_Leg_Length (cm)': np.round(np.random.uniform(8.5, 10, 150), 2)
}
dog_df = pd.DataFrame(dog_data)
dog_df['Class'] = 'Dog'
cat_df = pd.DataFrame(cat_data)
cat_df['Class'] = 'Cat'
rabbit_df = pd.DataFrame(rabbit_data)
rabbit_df['Class'] = 'Rabbit'
animal_dataset = pd.concat([dog_df, cat_df, rabbit_df], ignore_index=True)
x_train, x_test, y_train, y_test = train_test_split(animal_dataset.drop('Class', axis = 1), animal_dataset['Class'], random_state = 0)
knn = DecisionTreeClassifier(random_state = 0)
knn.fit(x_train, y_train)
print(knn.score(x_test, y_test))
joblib.dump(knn, "animal_model.pkl")
print("Model saved successfully!")
