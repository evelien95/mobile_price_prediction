import streamlit as st
import pandas as pd
import numpy as np
import joblib
from sklearn.neighbors import NearestNeighbors

BASE = '/content/drive/MyDrive/MobilePriceProject'
df = pd.read_csv(f'{BASE}/data/smartphones_clean.csv')
art = joblib.load(f'{BASE}/model/recommender_artifacts.pkl')
scaler = art['scaler']
FEATURES = art['features']

def recommend(min_price, max_price, wanted, need_5g, brands, n=5):
    pool = df[(df['price'] >= min_price) & (df['price'] <= max_price)]
    if need_5g:
        pool = pool[pool['has_5g'] == 1]
    if brands:
        pool = pool[pool['brand_name'].isin(brands)]
    if len(pool) == 0:
        return pool
    X = scaler.transform(pool[FEATURES])
    user = scaler.transform(pd.DataFrame([wanted])[FEATURES])
    knn = NearestNeighbors(n_neighbors=min(n, len(pool)))
    knn.fit(X)
    dist, idx = knn.kneighbors(user)
    out = pool.iloc[idx[0]].copy()
    out['match_percent'] = (100 * (1 - dist[0] / np.sqrt(len(FEATURES)))).clip(0, 100).round(1)
    return out

st.title('📱 Smartphone Recommender')
st.write('Tell us your budget and requirements and get the top 5 matching phones.')

pmin = int(df['price'].min())
pmax = int(df['price'].max())
budget = st.slider('Budget (₹)', pmin, pmax, (15000, 30000), step=1000)

col1, col2 = st.columns(2)
with col1:
    ram = st.selectbox('RAM (GB)', [2, 3, 4, 6, 8, 12, 16], index=4)
    storage = st.selectbox('Storage (GB)', [32, 64, 128, 256, 512], index=2)
    battery = st.slider('Battery (mAh)', 2000, 7000, 5000, step=100)
    camera = st.slider('Rear camera (MP)', 8, 200, 50)
with col2:
    screen = st.slider('Screen size (inches)', 4.5, 8.0, 6.5, step=0.1)
    speed = st.slider('Processor speed (GHz)', 1.0, 3.5, 2.5, step=0.1)
    refresh = st.selectbox('Refresh rate (Hz)', [60, 90, 120, 144, 165], index=2)
    need_5g = st.checkbox('Need 5G')

brands = st.multiselect('Preferred brands (optional)', sorted(df['brand_name'].unique()))

if st.button('Recommend Top 5 Phones'):
    wanted = {'ram_capacity': ram, 'internal_memory': storage,
              'battery_capacity': battery, 'primary_camera_rear': camera,
              'screen_size': screen, 'processor_speed': speed,
              'refresh_rate': refresh}
    res = recommend(budget[0], budget[1], wanted, need_5g, brands)
    if res.empty:
        st.warning('No phones found. Try a wider budget or fewer filters.')
    else:
        for rank, (_, r) in enumerate(res.iterrows(), start=1):
            st.subheader(f"{rank}. {r['brand_name']} {r['model']}")
            c1, c2, c3 = st.columns(3)
            c1.metric('Price', f"₹{int(r['price']):,}")
            c2.metric('Match', f"{r['match_percent']}%")
            c3.metric('Rating', str(r.get('avg_rating', 'N/A')))
            st.write(f"RAM: {r['ram_capacity']:.0f} GB | Storage: {r['internal_memory']:.0f} GB | "
                     f"Battery: {r['battery_capacity']:.0f} mAh | Rear camera: {r['primary_camera_rear']:.0f} MP")
            st.write(f"Screen: {r['screen_size']} in, {r['refresh_rate']:.0f} Hz | "
                     f"Processor: {r['processor_brand']} ({r['num_cores']:.0f} cores, {r['processor_speed']} GHz) | "
                     f"5G: {'Yes' if r['has_5g'] == 1 else 'No'}")
            st.divider()
    st.caption('Prices and specs come from a dataset snapshot and may differ from current market prices.')
