from pathlib import Path
import sys
here=Path(__file__).resolve().parent
for directory in (here,here.parent,here.parents[1]/'qa-snow-r08/server'):
    if (directory/'companion_server.py').exists():
        sys.path.insert(0,str(directory))
        break
from companion_server import CompanionOnlyEngine
from spiremate.llm_companion import _pet_reply

def test_emotion(tmp_path):
    engine=CompanionOnlyEngine(tmp_path)
    mate=engine.spiremate_companion
    mate.update_config({'api_key':'test-only'})
    turns=[]
    mock=iter(['[mood=shy] 今天一起爬塔吧。','好呀。','[mood=happy]','普通内容。'])
    def provider(cfg,messages):
        turns.append(messages[-1]['content'])
        return next(mock)
    mate._transport=provider
    def send(**kw):
        return engine.handle_request(dict(op='spmt_private_chat',id=1,game='qa',card_id='builtin_echo_defect',message='hello',**kw),b'')
    a=send(pet_emotion=True)
    assert a['text']=='今天一起爬塔吧。' and a['emotion']=='shy'
    assert send(pet_emotion=True)['emotion']=='neutral'
    assert '今天一起爬塔吧。' in turns[1] and '[mood=' not in turns[1].split('玩家：hello\n用一两句')[0]
    assert send(pet_emotion=True)['error']=='empty_reply'
    assert 'emotion' not in send() and '[mood=' not in turns[3]
    assert len(turns)==4
def test_sanitize():
    assert _pet_reply(' [mood=SHY] 好呀 [mood=happy]')==('好呀','shy')
    assert _pet_reply('[mood=nope]好')==('好','neutral')
    assert _pet_reply('你好[mood=happy]')==('你好','neutral')
    assert _pet_reply('hello')==('hello','neutral')
