import streamlit as st
import pandas as pd
from sklearn.neighbors import NearestNeighbors

ratings = pd.read_csv('ratings.csv', usecols=['userId', 'movieId', 'rating'])
movies = pd.read_csv('movies.csv', usecols=['movieId', 'title'])

popular = ratings['movieId'].value_counts()
popular_ids = popular[popular >= 50].index
ratings = ratings[ratings['movieId'].isin(popular_ids)]

df = ratings.merge(movies, on='movieId')
matrix = df.pivot_table(index='userId', columns='title', values='rating').fillna(0)
matrixTranspose = matrix.T

knn = NearestNeighbors(metric='cosine', algorithm='brute', n_neighbors=6)
knn.fit(matrixTranspose)

def RekomendasiMovies(nama_film):
    idx = matrixTranspose.index.get_loc(nama_film)
    distances, indices = knn.kneighbors(
        matrixTranspose.iloc[idx].values.reshape(1, -1)
    )
    hasil = []
    for i in range(1, len(distances[0])):
        hasil.append({
            'Film': matrixTranspose.index[indices[0][i]],
            'Skor': round(1 - distances[0][i], 2)
        })
    return hasil

st.title("🎬 Movie Recommendation System")
st.write("Sistem rekomendasi film menggunakan KNN Collaborative Filtering")

film = st.selectbox("Pilih film:", sorted(matrixTranspose.index))

if st.button("Rekomendasikan!"):
    hasil = RekomendasiMovies(film)
    st.subheader(f"Rekomendasi untuk '{film}':")
    for i, h in enumerate(hasil, 1):
        st.write(f"{i}. {h['Film']} (Skor: {h['Skor']})")