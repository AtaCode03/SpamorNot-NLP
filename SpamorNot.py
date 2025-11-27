import pandas as pd
import nltk
import re
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer 
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import confusion_matrix


nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')

data = pd.read_csv("Spam_part1.csv", encoding="latin-1")
if set(['v1', 'v2']).issubset(data.columns):
    data = data[['v1', 'v2']].copy()
else:
    data.drop(columns=["Unnamed: 2", "Unnamed: 3", "Unnamed: 4"], errors='ignore', inplace=True)

data.columns = ['etiket','metin']
print(data.isna().sum())


metin = list(data.metin)
lematizer = WordNetLemmatizer()

corpus = []

for i in range(len(metin)):
    r = re.sub('[^a-zA-Z]',' ',metin[i])
    r = r.lower()
    r = r.split()
    r = [word for word in r if word not in set(stopwords.words('english'))]
    r = [lematizer.lemmatize(word) for word in r]
    r = ' '.join(r)
    
    corpus.append(r)

data['metin2'] = corpus
# print(data.metin2)

x = data.metin2
y = data.etiket
x_train, x_test, y_train, y_test = train_test_split(x,y,test_size=0.2, random_state=42)

cv = CountVectorizer()
x_train_cv = cv.fit_transform(x_train)

dt = DecisionTreeClassifier()
dt.fit(x_train_cv, y_train)

x_test_cv = cv.transform(x_test)
prediction = dt.predict(x_test_cv)

c_matrix = confusion_matrix(y_test,prediction)
print(c_matrix)

accuracy = 100*(sum(sum(c_matrix)) - c_matrix[1,0] - c_matrix[0,1]) / sum(sum(c_matrix))
print(f"Başarım oranı: {accuracy:.2f}")

yeni_metin = "Congratulations! You've won a $1,000 Walmart gift card. Click here to claim your prize."
r = re.sub('[^a-zA-Z]', ' ', yeni_metin)
r = r.lower()
r = r.split()
r = [word for word in r if word not in set(stopwords.words('english'))]
r = [lematizer.lemmatize(word) for word in r]
r = ' '.join(r)

yeni_metin_cv = cv.transform([r])
tahmin = dt.predict(yeni_metin_cv)
print(f"Tahmin edilen etiket: {tahmin[0]}")
