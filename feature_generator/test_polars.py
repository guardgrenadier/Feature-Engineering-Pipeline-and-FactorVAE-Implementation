import pandas as pd
import polars as pl
import config as cfg
import os
from datetime import datetime
df = pl.read_parquet('./my_quant_data/ashare_minute5/dt=2025-11-12/data.parquet')

df = df[:25]
print(df)

df_pd = pd.DataFrame(
    {
        'a': [11.00,11.05,11.1,11.2,11.5],
        'b': [None,11.05,11.1,11.2,11.5],
        'c': [11.00,11.05,None,11.2,11.5]
    }
)

df = pl.from_pandas(df_pd)

print(df.with_columns(
    pl.col('b').pct_change().alias('b_pct'),
    pl.col('c').pct_change().alias('c_pct'),
    pl.col('c').mean().alias('c_mean'),
    pl.col('c').std().alias('c_std'),
    pl.col('c').skew().alias('c_skew'),
))

df_2 = pd.DataFrame(
    {
        'stock_code': ['000001.SZ', '000002.SZ', '000003.SZ','000001.SZ', '000002.SZ', '000003.SZ','000001.SZ', '000002.SZ', '000003.SZ'],
        'date': ['2021-01-01','2021-01-01','2021-01-01','2021-01-02','2021-01-02','2021-01-02','2021-01-03','2021-01-03','2021-01-03'],
        'open': [11,12,13,10,12,14,12,10,10],
        'ind': ['a','a','c','a','a','c','a','a','c']
    }
)

df2 = pl.from_pandas(df_2)
df2 = df2.select(
    pl.col('stock_code').cast(pl.Categorical),
    pl.col('date').cast(pl.Date),
    pl.col('open').cast(pl.Float64),
    pl.col('ind').cast(pl.Categorical)
).sort('stock_code', 'date')
print(df2)

df2.write_parquet('./feature_generator/lazy.parquet')

df3 = pl.scan_parquet('./feature_generator/lazy.parquet')

df3 = df3.with_columns(
    pl.col('open').pct_change().over('stock_code').alias('test'),
)
df3 = df3.with_columns(
    pl.col('test').mean().over('date', 'ind').alias('test2')
)

df3 = df3.with_columns(
    (
        (pl.col('open').rolling_rank(window_size=3, min_samples=2)
      .over('stock_code')
    - 1)
    / ( 3 - 1)  
      )
      .alias(f'rolling_rank')
)

df_final = df3.collect(engine='streaming')
print(df_final)



citic = pl.scan_parquet(
            os.path.join(cfg.L1_BRONZE_CITIC_DAILY_DIR, '**/*.parquet'),
            hive_partitioning=True
        ).rename({'index_code': cfg.STOCK_COL})
        
market = pl.scan_parquet(
            os.path.join(cfg.L1_BRONZE_MARKET_INDEX_DAILY_DIR, '**/*.parquet'), 
            hive_partitioning=True
        ).rename({'index_code': cfg.STOCK_COL})
        
q_joined = pl.concat([citic, market])

print(q_joined)


market = pd.DataFrame(
    {
        'stock_code': ['000000.SZ', '000000.SZ', '000000.SZ'],
        'date': ['2021-01-01','2021-01-02','2021-01-03'],
        'open': [101,102,103],
        }
)
market = pl.from_pandas(market)

a = set(df2.columns)
b = set(market.columns)

c = a - b
print(c)


'''
market = market.select(
    pl.col('stock_code').cast(pl.Categorical),
    pl.col('date').cast(pl.Date),
    pl.col('open').cast(pl.Float64),
).sort('stock_code', 'date')
suffix = market.select('stock_code').unique().to_dict(as_series=False)
print(suffix)
print(
    df_final.join(market, on='date', how='left', suffix=f'_{suffix}')
    )
'''

df = pl.scan_parquet(
                     os.path.join(cfg.L3_GOLD_STOCK_FEATURES_DIR, '**/*.parquet'),
                      hive_partitioning=True,
                      )

df = df.select(
    pl.col(cfg.STOCK_COL),
    pl.col(cfg.DATE_COL),
    pl.col('lnret'),
    pl.col('lnret_000001.SH'),
    pl.col('lnhighret_000001.SH'),
    pl.col('twap'),
    pl.col('vwap'),
    pl.col('dt')
)

print(df.describe())

