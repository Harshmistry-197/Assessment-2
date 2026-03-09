import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score


class Employee:
    def __init__(self, path, test_size = 0.2, random_state = 4):
        self.path = path
        self.test_size = test_size
        self.random_state = random_state

        self.df = None
        self.X = None
        self.y = None

        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None

    def load_data(self):
        print("Loading data...")
        self.df = pd.read_csv(self.path)
        print(f"Data loaded with rows and columns: {self.df.shape}")

    def analysis(self):

        print("Analyzing data...")
        print(self.df.info())
        print(self.df.describe())
        print("Checking missing values...")
        print(self.df.isnull().sum())
        print("Checking for duplicates...")
        print(self.df.duplicated().sum())

    def split_x_and_y(self):
        print("Splitting data...")
        self.X = self.df.drop(columns=['student_id', 'placement_status'])
        self.y = self.df['placement_status']
        print(self.X.head())
        print(self.y.head())


    def eda_and_outliers(self):
        print("Heatmap of the data")
        corr = self.X.corr(numeric_only=True)
        sns.heatmap(corr, annot=True)
        plt.show()

        print("Pie chart of data")
        cols = ['gender', 'branch', 'hackathon_participation']
        for i, col in enumerate(cols):
            plt.subplot(2,2,i+1)
            plt.grid(alpha=0.2)
            plt.title(col)
            plt.pie(self.X[col].value_counts(), autopct='%1.1f%%', labels=self.X[col].value_counts().index)
        plt.tight_layout()
        plt.show()

        print("Boxplot of data")
        cols = ['internship_count', 'project_count', 'certifications_count', 'coding_skills_score',
                'communication_skills_score', 'soft_skills_score']
        for i,col in enumerate(cols):
            plt.subplot(3,3,i+1)
            plt.grid(alpha=0.2)
            plt.title(col)
            sns.boxplot(x=self.X[col], data=self.X)
        plt.tight_layout()
        plt.show()


    def feature_encoding(self):
        print("Encoding Feature...")
        le = LabelEncoder()
        cols = ['gender', 'hackathon_participation', 'branch']
        for i, col in enumerate(cols):
            self.X[col] = le.fit_transform(self.X[col])
            print(self.X[col].head())

        self.X = pd.get_dummies(data=self.X, columns=['branch'], drop_first=True, dtype=int)
        print(self.X.head())

    def train_test_split(self):
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(self.X, self.y,
                                                                                random_state=self.random_state,
                                                                                test_size=self.test_size)


    def feature_scaling(self):
        scaler = StandardScaler()
        self.X_train = scaler.fit_transform(self.X_train)
        self.X_test = scaler.transform(self.X_test)


    def model_training(self):
        rfc = RandomForestClassifier(n_estimators=20, max_depth=8, min_samples_leaf=2, verbose=2,
                                     random_state=self.random_state)
        rfc.fit(self.X_train, self.y_train)

        return rfc

    def model_evaluation(self, rfc):
        y_pred = rfc.predict(self.X_test)
        print(f"The classification report is \n{classification_report(y_pred, self.y_test)}")
        print(f"The confusion matrix is \n{confusion_matrix(y_pred, self.y_test)}")
        print(f"The accuracy is \n{accuracy_score(y_pred, self.y_test)}")




def main():
    file_path = "Data.csv"
    obj = Employee(file_path)
    obj.load_data()
    obj.analysis()
    obj.split_x_and_y()
    obj.eda_and_outliers()
    obj.feature_encoding()
    obj.train_test_split()
    obj.feature_scaling()
    classifier = obj.model_training()
    obj.model_evaluation(classifier)

if __name__ == "__main__":
    main()
