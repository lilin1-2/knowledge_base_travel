import json
import re
from pathlib import Path
from typing import Dict, List

from langchain_text_splitters import RecursiveCharacterTextSplitter

from processor.import_processor.base import BaseNode
from processor.import_processor.exceptions import StateFieldError
from processor.import_processor.state import ImportGraphState

class NodeDocumentSplit(BaseNode):
    name = "node_document_split"

def process(self, state:ImportGraphState):
    print("node_document_split is running...")

    md_content, file_title, md_path = self._self_1_get_input(state)
    sections, title_count, lines_count = self._step_2_split_by_title(md_content, file_title)
    sections = self._step_3_handle_no_title(md_content, sections, title_count, file_title)
