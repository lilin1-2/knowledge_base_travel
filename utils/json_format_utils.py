import json


def serialize_json(data, indent=None, ensure_ascii=False) -> str:
    """
    把 dict / list 序列化成便于日志查看的 JSON 字符串

    :param data: 待序列化对象
    :param indent: 缩进格数，传 4 就是漂亮的换行格式
    :param ensure_ascii: 默认 False，中文原样输出，不会被转成 \\uXXXX
    """
    return json.dumps(data, ensure_ascii=ensure_ascii, indent=indent)
