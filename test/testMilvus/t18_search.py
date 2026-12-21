"""
t18：三种检索对比（手敲练习，内容自己填）

目标
    用同一句大白话查询，分别跑稠密 / 稀疏 / 混合（RRF），对比三份结果的排序差异。

运行
    PYTHONPATH=. .venv/Scripts/python.exe test/testMilvus/t18_search.py

查询词就用
    "连不上无线控制器"

完成判据
    1. 三路都能出结果（每路 top3 即可）
    2. 你能指着终端说：稠密的第一名是「意思像」的那块，稀疏的第一名是「词一样」的那块
    3. 混合结果里，两路都靠前的块被排到了前面

容易踩的坑
    - 检索的 metric_type 必须和 t16 建索引时一致（L2 对 L2，IP 对 IP）
    - hybrid_search 的两个请求是 AnnSearchRequest，不是普通 dict
    - RRFRanker(k=60) 的 k 是平滑常数，不是返回条数；返回条数是 limit
    - 每实现一路就先单独跑通，别三路写完才一起跑（否则错了分不清是哪路）
"""
