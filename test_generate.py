from langchain_ollama import OllamaLLM
import json, sys
try:
    inst = OllamaLLM(model='llama2')
    print('INST_OK')
    res = inst.generate(['Hello, how are you?'])
    print('RES_TYPE:'+str(type(res)))
    gens = getattr(res, 'generations', None)
    print('HAS_GENERATIONS:'+str(bool(gens)))
    if gens:
        print('GEN0:', repr(gens[0][0]))
        # try to print text/content
        gen0 = gens[0][0]
        text = getattr(gen0, 'text', None) or getattr(gen0, 'content', None)
        print('GEN0_TEXT:'+str(text))
    else:
        print('RES_REPR:'+str(res))
except Exception as e:
    print('ERR:'+str(e))
    sys.exit(0)
