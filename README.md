# 细粒度情感分析与舆情监测（Streamlit）

## 在线使用（Streamlit Community Cloud）

1. 将本目录作为一个独立仓库推到 GitHub（仓库根目录包含 `app.py`）。
2. 打开 https://streamlit.io/cloud ，选择该仓库并部署。
3. 部署成功后会得到一个公开链接，其他人无需你本机开机即可直接访问。

## 本地运行

```bash
pip install -r requirements.txt
streamlit run app.py
```

首次运行会自动从 Hugging Face 下载模型（需要网络）。

## 功能

- Tab1：单文本情感极性分析 + 半圆仪表盘展示置信度
- Tab2：显式情感 vs 隐式情感对比 + 科普说明
- Tab3：一键生成 10-15 条模拟舆情数据 + 批量情感统计 + 口碑饼图大屏
