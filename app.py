from flask import Flask, request, jsonify, render_template
import pickle
import pandas as pd
from ValuePredict import ValuePredict


app = Flask(__name__)

@app.route('/')
def home():
    return render_template("index.html")  # 會找 templates/index.html

@app.route('/api/calculate', methods=['POST'])
def calculate():
    try:
        data = request.get_json(silent=True) or {}
        # print(data)
        
        VP = ValuePredict()
        VP.df_clean(data)          # 準備 self.df / self.df_scale / self.explainer / self.cpi 等
        pred = VP.predict()        # 你的預測
        chart_b64, shap_meta = VP.plot_cost_detail()

        return jsonify({
            "status": "ok",
            "data": pred,
            "chart_base64": f"data:image/png;base64,{chart_b64}",         # 前端 <img src="data:image/png;base64,..." />
            "shap_meta": shap_meta
        })
    except Exception as e:
        print(str(e))
        return jsonify({"status": "error", "error": str(e)}), 500

if __name__ == '__main__':
    app.run(host="0.0.0.0", port=5001)


