from pathlib import Path

from processor.import_processor.base import BaseNode, setup_logging
from processor.import_processor.exceptions import (
    FileProcessingError,
    StateFieldError,
    ValidationError,
)
from processor.import_processor.state import ImportGraphState

"""
class NodeXxx(BaseNode):
    name = "node_xxx"

    def process(self, state):
        data = self._step_1_get_inputs(state)         #校验 + 取输入
        result = self._step_2_do_something(data)      #核心动作
        state["某字段"] = result                       #写回 state
        return state

    def _step_1_get_inputs(self, state):
        ...   # 只写签名 + 一句注释：收回什么，返回什么
    def _step_2_do_something(self, data):
        ...   # 空方法体，先 return 一个假值

"""
