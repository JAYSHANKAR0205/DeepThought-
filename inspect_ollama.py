from langchain_ollama import OllamaLLM
import json, sys
print('CLASS_ATTRS:' + json.dumps([m for m in dir(OllamaLLM) if not m.startswith('_')]))
try:
    inst = OllamaLLM(model='llama2')
    print('INST_OK')
    print('callable:' + str(callable(inst)))
    print('has_generate:' + str(hasattr(inst,'generate')))
    print('has_predict:' + str(hasattr(inst,'predict')))
    print('has_chat:' + str(hasattr(inst,'chat')))
    print('has_complete:' + str(hasattr(inst,'complete')))
    print('has_call:' + str(hasattr(inst,'call')))
    print('INST_DIR:' + json.dumps([m for m in dir(inst) if not m.startswith('_')][:200]))
except Exception as e:
    print('INST_ERR:' + str(e))
    sys.exit(0)
