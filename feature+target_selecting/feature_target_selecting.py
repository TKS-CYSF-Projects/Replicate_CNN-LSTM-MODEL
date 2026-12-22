import pandas as pd

df = pd.read_csv("/Users/amber/PycharmProjects/Grade9CYSF+TKS_Replicate_CNN-LSTM+MODEL/Data/Processed/clean_bridge_dataset_V1.csv")

features = [
    'vibration_rms',
    'vibration_peak',
    'avg_temp_2h',
    'avg_temp_1d',
    'temp_deviation_2h',
    'wind_max_gust_2h',
    'wind_avg_2h',
    'wind_max_gust_1d',
    'wind_avg.1d',
    'forecast_score_next_30d',
    'degradation_score',
    'fft_peak_freq',
    'fft_magnitude',
    ]
targets = df[['damage_class' , 'structural_condition']]

print(df[features])