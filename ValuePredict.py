import pickle
from sklearn.neighbors import KNeighborsRegressor
from scipy import stats
import re
import pandas as pd
import os
import numpy as np

from matplotlib.patches import FancyBboxPatch
import matplotlib.patches as mpatches
from matplotlib.ticker import FuncFormatter
import shap
import matplotlib.pyplot as plt
# 中文呈現
plt.rcParams['font.family'] = ['Microsoft JhengHei']
import matplotlib
matplotlib.use("Agg")

import time
import warnings
warnings.simplefilter("ignore", category=UserWarning)
warnings.simplefilter(action='ignore', category=FutureWarning)

import io, base64
from datetime import datetime


class ValuePredict():
    def __init__(self):
        self.get_pickle()
        self.main_col = ['基地面積', '建築面積', '總樓地板面積', '地上層數',
                         '地下層數', '建造時間', '北中南', '建築構造',
                         '外牆-磁磚類', '外牆-石材類', '外牆-塗料類', '外牆-金屬類',
                         '外牆-清水模類', '外牆-玻璃類', '外牆-未分類']

    def _normalize_material_text(self, s: str) -> str:
        """把分隔符統一成 '、'，去空白，方便比對。"""
        if pd.isna(s):
            return ""
        s = str(s)
        # 常見分隔符轉成 '、'
        s = s.replace('\n', '、').replace(',', '、').replace('，', '、').replace('/', '、').replace(';', '、').replace('；', '、')
        # 去空白
        s = re.sub(r'\s+', '', s)
        return s
    
    def add_exterior_wall_categories(self, df: pd.DataFrame, src_col: str = "外牆材質") -> pd.DataFrame:
        """
        依 '外牆材質' 欄位內容，自動產生六大類 one-hot 欄位：
        外牆-磁磚類 / 外牆-石材類 / 外牆-塗料類 / 外牆-金屬類 / 外牆-混凝土類 / 外牆-玻璃類
        """
        # 各大類的關鍵詞（盡量涵蓋你給的清單；必要時可再擴充）
        patterns = {
            "外牆-磁磚類": [
                r"二丁掛(?:磚)?", r"丁掛磚", r"小口磚", r"山形磚", r"平磚", r"橫紋磚",
                r"岩面磚", r"馬賽克(?:壁磚)?", r"INAX磁磚", r"外牆磚", r"面磚", r"磁磚"
            ],
            "外牆-石材類": [
                r"天然石材", r"花崗石", r"大理石", r"石材(?!漆)",   # 避開「石材漆/石頭漆」
                r"抿石子|抿石", r"斬石子", r"半鑿面磚", r"抹暗石", r"石材"
            ],
            "外牆-塗料類": [
                r"耐候塗料", r"塗料", r"晴雨漆",
                r"石頭漆", r"仿石頭漆", r"仿清水模塗料"
            ],
            "外牆-金屬類": [
                r"金屬格柵|金屬隔柵", r"鋁格柵|鋁擠型格柵",
                r"鋁包板|鋁包版", r"鋁板|金屬板", r"烤漆金屬板|烤漆鋁包板|烤漆鋁格柵",
                r"鋁擴張網|擴張網|熱浸鍍鋅擴張網", r"沖孔鋁板"
            ],
            "外牆-清水模類": [
                r"清水混凝土", r"後製清水模", r"水泥板", r"清水模"
            ],
            "外牆-玻璃類": [
                r"玻璃欄杆", r"玻璃帷幕", r"玻璃(?!纖維)", r"玻璃"  # 避開玻璃纖維等非外牆面材
            ],
        }
    
        # 先做一個標準化欄位供比對
        norm_col = f"{src_col}__norm"
        df[norm_col] = df[src_col].apply(self._normalize_material_text)
    
        # 預先建立結果欄位，預設 0
        for cat in patterns.keys():
            df[cat] = 0
    
        # 逐列比對：任一關鍵詞命中即標 1（多材質會同時多欄位為 1）
        for idx, text in df[norm_col].items():
            if not text:
                continue
            for cat, pats in patterns.items():
                hit = any(re.search(pat, text) for pat in pats)
                if hit:
                    df.at[idx, cat] = 1
    
        #（可選）如果完全沒有命中任何一類，可以加一個「外牆-未分類」
        unmatched_mask = (df[[*patterns.keys()]].sum(axis=1) == 0)
        if "外牆-未分類" not in df.columns:
            df["外牆-未分類"] = 0
        df.loc[unmatched_mask, "外牆-未分類"] = 1
    
        # 清理中間欄位
        df.drop(columns=[norm_col], inplace=True)
    
        return df
    
    def get_encode(self, data):
        encoded_list = []
        for en in self.en_list:
            encoded = en.transform(data)
            encoded_list.append(encoded)
            
        mean_encoded = np.median(encoded_list, axis = 0)
        return pd.DataFrame(mean_encoded)
    
    def get_pickle(self):
        with open('./model/knn_list.pkl', 'rb') as f:
            self.knn_list = pickle.load(f)

        self.mean_std = pd.read_excel('./model/mean_std_df.xlsx', index_col = 0)
        
        return
    
    def df_clean(self, json_params):
        df = pd.DataFrame(json_params.values()).T
        df.columns = ['營建年份', '縣市別', '建築構造', '基地面積',
                        'switch1', '建築面積', '建蔽率',
                        'switch2', '總樓地板面積', '容積率',
                        'switch3', '地上層數', '樓高',
                        'switch4', '地下層數', '地下深度',
                        '外牆材質', '建造時間', '細項比例']

        area_list = [['台北市', '新北市', '基隆市', '桃園市', '新竹市', '新竹縣'],
                     ['苗栗縣', '台中市', '彰化縣', '雲林縣', '南投縣'],
                     ['嘉義縣', '嘉義市', '台南市', '高雄市', '屏東縣'],
                     ['台東縣', '花蓮縣', '宜蘭縣', '澎湖縣', '金門縣', '連江縣']]
        

        # 清整
        df = df.fillna('').replace('', 0.0)
        df_num_cols = ['基地面積', '建築面積', '建蔽率', '總樓地板面積', '容積率',
                       '地上層數', '樓高', '地下層數', '地下深度', '建造時間']
        df[df_num_cols] = df[df_num_cols].astype('float')
        
        num_cols = list(self.mean_std.columns)
        
        df['北中南'] = [sum(i if city in area_list[i] else 0 for i in range(len(area_list)))\
                        for city in df['縣市別'].values]
        df['建築構造'] = [['RC', 'Mix', 'SC', 'SRC'].index(x) for x in df['建築構造'].values]
        df['外牆材質1'] = [', '.join(a) for a in df['外牆材質']]

        df['建築面積'] = [a if round(a, 4) > 1e-4 else round(f*r, 4) for (f, a, r) in df[['基地面積', '建築面積', '建蔽率']].values]
        df['總樓地板面積'] = [a if round(a, 4) > 1e-4 else round(f*r, 4) for (f, a, r) in df[['基地面積', '總樓地板面積', '容積率']].values]
        df['地上層數'] = [a if round(a, 4) > 1e-4 else round(r/3.4, 0) for (a, r) in df[['地上層數', '樓高']].values]
        df['地下層數'] = [a if round(a, 4) > 1e-4 else round(r/4.4, 0) for (a, r) in df[['地下層數', '地下深度']].values]
        df['建造時間'] = [a if round(a, 4) > 1e-4 else 40 for a in df['建造時間'].values]
        df = self.add_exterior_wall_categories(df, '外牆材質1')

        df[num_cols] = round((df[num_cols]-self.mean_std.loc['mean', num_cols])/self.mean_std.loc['std', num_cols], 4)
        

        self.ratios     = [round(float(x), 2) for x in list(df['細項比例'].values[0].values())]
        self.build_year = df['營建年份'].values.tolist()
        self.df_scale   = df[self.main_col]
        self.log_df     = df

        return

    def predict(self):
        pred_list = []
        for knn in self.knn_list:
            pred_list.append(knn.predict(self.df_scale))
        # 改為中位數（如你原本想要的）
    
        mean = np.mean(pred_list)
        std_err = np.std(pred_list, ddof=1) / np.sqrt(len(pred_list)) # 或 np.std(data, ddof=1) / np.sqrt(len(data))
        
        confidence_level = 0.95
        lower, upper = stats.norm.interval(confidence_level, loc=mean, scale=std_err.tolist())

        # 物價指數回推當年度物價
        CPI_data = pd.read_excel('./model/物價指數.xlsx')
        CPI_data.index = CPI_data['統計期']
        
        base = 110
        json_list = {'cost_value' : []}
        for (y, c, l, u) in zip(self.build_year, [mean], [lower], [upper]):
            std_cpi = CPI_data.loc[str(int(base))+'年', '營造工程總指數']
            now_cpi = CPI_data.loc[str(int(y))+'年', '營造工程總指數']

            self.cpi = now_cpi/std_cpi

            # 訓練時單位為百萬，除以100變成億
            cost_95_upper = round(u*self.cpi/100, 2)
            cost_pred     = round(c*self.cpi/100, 2)
            cost_95_lower = round(l*self.cpi/100, 2)

            json_return = {'cost_95_upper' : cost_95_upper,
                           'cost_pred' : cost_pred,
                           'cost_95_lower' : cost_95_lower,}

            json_list['cost_value'].append(json_return)
        
        self.cost_pred = cost_pred
        return json_list


    def plot_cost_detail(self,
                         labels   = ['假設工程', '結構體工程', '機電工程', '室內裝修工程', '外牆裝修工程', '門窗工程', '空調工程', '智慧建築工程'],
                         currency = 'NT$(億)',
                         title    = '成本細項拆分',
                         save_path=None):
        """
        total_cost: 總成本（數值）
        ratios: 比例清單（會自動正規化到加總=1）
        labels: 各細項名稱清單（長度需與 ratios 相同；預設 c1..cN）
        currency: 貨幣字首
        title: 圖表標題
        save_path: 若給路徑，會另存圖檔（.png）
        """
        ratios = np.asarray(self.ratios, dtype=float)/100
        total_cost = self.cost_pred
        if labels is None:
            labels = [f'c{i+1}' for i in range(len(ratios))]
    
        amounts = ratios * float(total_cost)
        df = pd.DataFrame({'項目': labels, '比例': ratios, '金額': amounts})
        df = df.sort_values('金額', ascending=True).reset_index(drop=True)
    
        # 畫橫向長條圖
        fig_h = 4 + 0.45 * len(df)   # 依項目數自動增高
        fig, ax = plt.subplots(figsize=(9, fig_h))
        y = np.arange(len(df))
        bars = ax.barh(y, df['金額'])
    
        ax.set_yticks(y, df['項目'])
        ax.set_xlabel('金額(億)')
        ax.set_title(title)
    
        # x 軸金額格式（加上貨幣與千分位）
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{currency}{x:,.0f}"))
    
        # 在每個 bar 後方標註「金額（百分比）」
        for i, (val, ratio) in enumerate(zip(df['金額'], df['比例'])):
            ax.text(val, i, f" {currency}{val:,.2f}  ({ratio*100:.2f}%)",
                    va='center', ha='left')
    
        plt.tight_layout()
    
        # if save_path:
        #     plt.savefig(save_path, dpi=150, bbox_inches='tight')
        #     print(f"圖表已儲存：{save_path}")
    
        # 存成 base64
        buf = io.BytesIO()
        fig.savefig(buf, format='png', dpi=150, bbox_inches='tight')
        buf.seek(0)
        img_b64 = base64.b64encode(buf.read()).decode('utf-8')

        # plt.show()
        # 關資源
        plt.close(fig)
        buf.close()

        # 也可回點中繼資料
        meta = {
            # "base_value": base,
            # "top_k": top_k,
            # "nsamples": nsamples,
            "timestamp": datetime.now().isoformat(timespec='seconds')
        }
        return img_b64, meta
