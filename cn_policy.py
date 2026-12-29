"""B2G per-generation policy. No raw prompts, reasoning or response text written to disk."""
import collections, json, re, time
from pathlib import Path
from b2g_state import state_dir

LOG=state_dir()/'b2g-events.jsonl'
HMM=re.compile(r'(?i)\bhmm+\b')
CHAIN=re.compile(r"(?:\b[A-Za-z]{2,}[\s-]+){112,}[A-Za-z]+")
HAN=re.compile(r'[\u3400-\u9fff]{4}')
def diagnostic(**fields):
    try:
        with LOG.open('a',encoding='utf8') as f:
            f.write(json.dumps(dict(ts=time.time(),**fields),separators=(',',':'))+'\n')
    except OSError:
        pass

def text_signal(text):
    if len(HMM.findall(text[-640:]))>=12 or len(HMM.findall(text[-2048:]))>=24:
        return 'hmm'
    if CHAIN.search(text[-3200:]):
        return 'word_chain'
    if len(text)>=128 and HAN.search(text[-512:]):
        counts=collections.Counter(t for t in (text[i:i+4] for i in range(max(0,len(text)-512),len(text)-3)) if HAN.fullmatch(t))
        if counts and max(counts.values())>=10:
            return 'han_phrase'

def history_risk(req):
    msgs=req.get('messages')
    if not isinstance(msgs,list):return False
    for msg in reversed(msgs[-12:]):
        if not isinstance(msg,dict) or msg.get('role')!='assistant':continue
        raw=msg.get('reasoning_content')
        if not isinstance(raw,str) or len(raw)<1500:continue
        return bool(text_signal(raw[-4096:]) or len(HMM.findall(raw[-64000:]))>=80)
    return False

class Monitor:
    def __init__(self,request,n_input,max_new,limit):
        opts=request.get('chat_template_kwargs')
        effort=request.get('reasoning_effort') or (opts.get('reasoning_effort') if isinstance(opts,dict) else None)
        level={'low':1024,'minimal':512,'medium':2048}.get(str(effort).lower(),6144)
        # 2026-12-27: the old size caps (1536/2048/3072 on long histories) fired
        # BEFORE the hardcut's tier budget (up to 3072) and grace, cutting the
        # thinking off again.  The hardcut now owns the per-tier budget.
        # 2026-12-29 round 2: the hardcut caps are now 4096 (standard initial)
        # and 5144 (hard / ceiling) plus a 512-token grace; a server cap of
        # 4096 (or max_new//2) would wrap before the hardcut gets there.
        # Raise these self-caps to 6144 and let the hardcut own the budget.
        size=6144
        self.risk=history_risk(request)
        self.cap=max(1,min(level,size,768 if self.risk else 6144,limit or 6144,
                           max(1,max_new*3//4) if max_new and max_new>0 else 6144))
        # A failed reasoning loop followed by tool results: wrap sooner
        # only for high-risk Chinese prose and optional tool use.
        if self.risk and request.get("tool_choice") in (None,"auto","none") and not any(request.get(k) for k in ("grammar","json_schema","response_format","guided_json","guided_regex")):
            from cn_body_guard import scope,profile
            recent=[m for m in request['messages'][-12:] if isinstance(m,dict)]
            if scope(request)[0] and any(m.get('role')=='tool' for m in recent) and any(
                m.get('role')=='assistant' and isinstance(m.get('content'),str) and profile(m['content'][-4096:]) for m in recent):
                self.cap=min(self.cap,384)
        self.ids=collections.deque(maxlen=4096)
        self.text=''
        self.hit=None
        self.reason=None
        self.n_input=n_input
        self.key=None
    def arm(self,key):
        self.key=key
        diagnostic(event='armed',id=key,n_input=self.n_input,cap=self.cap,risk=self.risk)
    def answer_settings(self,req,engine,tok,bias_api):
        # Allow normal tool turns and explicitly required tool calls. Only after a
        # forced end of thought, suppress optional tool and think special tokens.
        if (getattr(engine,'info',None) or {}).get('logit_bias')!=1:return req
        bias=bias_api.normalize(req.get('logit_bias'))
        for tag in ('<tool_call>','<think>'):
            token=tok.encode(tag,parse_special=True)
            if len(token)==1:bias[token[0]]=-100.0
        if sum(v==-100 for v in bias.values())>=len(tok.tokens):return req
        diagnostic(event='answer_only',id=self.key,n_input=self.n_input)
        out={**req,'logit_bias':bias}
        # B2G: the final answer phase is ordinary prose, not free-form reasoning.
        # Let the operator tune only that phase without touching the thinking
        # sampler. Values are read from a local JSON file, not from user input.
        # B2G: answer-phase defaults measured on the B2E replay set.  Thinking
        # keeps its own sampler; only the final prose turns down randomness and
        # adds presence pressure.  tuning.json can override individual values.
        tuning=dict(temperature=0.7,top_p=0.8,top_k=20,min_p=0.0,
                    presence_penalty=1.5,frequency_penalty=0.02,
                    repetition_penalty=1.02,penalty_last_n=1024)
        try:
            override=json.loads(Path(__file__).with_name('tuning.json').read_text(encoding='utf8'))
            if isinstance(override,dict):
                tuning.update(override)
        except (OSError, ValueError):
            pass
        for k in ('temperature','top_p','top_k','min_p','presence_penalty','frequency_penalty','repetition_penalty','penalty_last_n'):
            if k in tuning and tuning[k] is not None:
                out[k]=tuning[k]
        if tuning:
            diagnostic(event='answer_sampling',id=self.key,
                       **{k:out.get(k) for k in ('temperature','top_p','top_k','min_p','presence_penalty','frequency_penalty','repetition_penalty','penalty_last_n')})
        return out
    def feed(self,token,piece,count,clean,budget_only=False):
        if not self.hit:
            self.ids.append(token)
            self.text=(self.text+piece)[-4096:]
            if count%16==0:
                ids=list(self.ids)
                if len(ids)>=12 and len(set(ids[-12:]))==1:
                    self.hit='single_token'
                if not self.hit:self.hit=text_signal(self.text)
                if not self.hit and len(ids)>=128:
                    # Identical long passage, even if the period exceeds the local window.
                    tail=ids[-64:]
                    if any(v==tail[0] and ids[j:j+64]==tail for j,v in enumerate(ids[:-127])):
                        self.hit='repeated_span'
                    else:
                        w=ids[-384:]
                        total=len(w)-11
                        if len({tuple(w[j:j+12]) for j in range(total)})<=total*.55:
                            self.hit='ngram'
        if clean and (count>=self.cap or (self.hit and not budget_only)):
            # 2026-12-29: when the hardcut writer owns this thought, the server
            # must not wrap on a detector hit first (it would bypass hardcut's
            # loop nudge and its answer keeper).  Only the token budget remains
            # here; hardcut's own loop_mon sees the same stream and nudges.
            self.reason=(self.hit if not budget_only else None) or ('history_cap' if self.risk and self.cap in (384,768) else 'budget')
            return True
        return False
    def ending(self,tok,end,remain,forced,n):
        # Continue in the original request via Strata's native close/parse path.
        close='\n'+end+'\n\n'
        hint=('\n\n现在结束思考，直接写最终答案。不要再调用任何工具，不要再自问自答、做草稿或输出内心推演，'
              '不要夹杂任何英文语气词、英文草稿或犹豫词。只依据已有资料，用用户要求的语言和格式完整回答最后的问题。'
              '信息不足就明确说明，不编造，不复述同一观点。先覆盖用户要求的全部项目，各年和各部分篇幅均衡、展开充分，'
              '不要为了简短而只写几句，也不要写与问题无关的试探句。')
        if getattr(self,'cn_plain',False) and not forced:
            hint+='忽略历史回复中堆在一起的重复措辞。用自然的短句和常用词，一句只说一个意思。每段先给出结论，再写一条理由，用标点分句，不沿用旧回复的套话。'
        if forced:hint='' 
        for text in (hint+close,close,end):
            if len(tok.encode(text+forced,parse_special=True))<=max(1,remain//2):break
        diagnostic(event='wrap',id=self.key,reason=self.reason,n_input=self.n_input,cap=self.cap,at=n)
        return text+forced
