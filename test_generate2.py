from langchain_ollama import OllamaLLM
import json, sys
try:
    inst = OllamaLLM(model='llama3:latest')
    print('INST_OK')
    res = inst.generate(['Hello, how are you?'])
    print('RES_TYPE:'+str(type(res)))
    gens = getattr(res, 'generations', None)
    print('HAS_GENERATIONS:'+str(bool(gens)))
    if gens:
        print('GEN0_TEXT:'+str(getattr(gens[0][0], 'text', None) or getattr(gens[0][0], 'content', None)))
    else:
        print('RES_REPR:'+str(res))
except Exception as e:
    print('ERR:'+str(e))
    sys.exit(0)
