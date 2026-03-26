import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df=pd.read_csv('movie_metadata.csv')

print(df.head())
print(df.info())
print(df.describe())

print(df.isnull().sum())


#####VISUALIZATION####
sns.histplot(df['imdb_score'], bins=10, kde=True)  ### univariate analysis of imdb_score
plt.title('Distribution of IMDb Scores')
plt.xlabel("IMDB SCORE")
plt.ylabel("Frequency")
plt.show()


plt.scatter(x=df["budget"], y=df["imdb_score"])  ### bivariate analysis of budget and imdb_score
plt.title('Budget vs IMDb Score')
plt.xlabel("budget")
plt.ylabel("IMDB SCORE")
plt.show()

plt.scatter(x=df["gross"], y=df["imdb_score"])  ### bivariate analysis of gross and imdb_score
plt.title('Gross vs IMDb Score')   
plt.xlabel("gross")
plt.ylabel("IMDB SCORE")
plt.show()

sns.scatterplot(x=df["genres"], y=df["imdb_score"], data=df)  ### bivariate analysis of genre and imdb_score
plt.title("Genre vs IMDB SCORE")
plt.xlabel("Genre")
plt.ylabel("IMDB SCORE")        
plt.show()

sns.heatmap(df.corr(numeric_only=True), annot=True) ### correlation heatmap for numeric features
plt.title("Correlation Heatmap")
plt.show()

