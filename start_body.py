"""B2G: B2F plus a final-answer guard (leak/repetition/empty retry) and clean answer sampling."""
import sys,hashlib,os
from pathlib import Path

# Paths are installation-specific and are supplied by the environment.
BASE = Path(os.environ.get('STRATA_CONTROL_DIR') or Path.cwd()).expanduser().resolve()
SERVER = BASE / 'serve/server.py'
_profile = os.environ.get('STRATA_B2G_PROFILE', '').strip()
PROFILE = (Path(_profile).expanduser().resolve() if _profile else (BASE / 'qwen4-256k-profile-B2G.json').resolve())
sys.path.insert(0,str(Path(__file__).resolve().parent))
import cn_policy as qd
import cn_body_guard
import b2g_guard
import b2g_loop_guard
b2g_loop_guard.install(b2g_guard)
import b2g_hardcut
import b2g_search_flow
b2g_hardcut.install(b2g_guard)

def build():
    data=SERVER.read_bytes()
    if hashlib.sha256(data).hexdigest()!='c6357ef3d91e3a8d1fb7375a4aa45ccb581e951e94d7294e0ad9cb5479e473c8':
        raise RuntimeError('Strata server.py changed. B2G must be revalidated against the installed server.')
    src=data.decode('utf-8-sig').replace('\r\n','\n')
    def edit(anchor,replacement):
        nonlocal src
        if src.count(anchor)!=1:raise RuntimeError('Strata integration point changed: '+anchor[:60])
        src=src.replace(anchor,replacement)
    anchor='        room_cap = INKLING_ROOM_MIN_CAP if self.inkling else ANSWER_ROOM_MIN_CAP'
    edit(anchor,'''        b2d = _b2d_policy.Monitor(sampling or {},len(ids),max_new,budget) if thinking else None
        if b2d is not None:
            budget=b2d.cap
'''+anchor)
    anchor='        parser = RawCompletionParser(thinking) if raw else self.parser_cls(\n'
    edit(anchor,'''        if b2d is not None:
            b2d.cap=budget
'''+anchor)
    anchor='        setattr(cancel, "_strata_request_id", request_id)'
    edit(anchor,anchor+'''
        cn_guard=cn_body_guard.BodyGuard(sampling or {},request_id,forced_text,self.engine)
        cn_plain=bool(cn_guard.plan or getattr(cn_guard,'dual',False))
        cn_eligible=not cn_guard.disabled
        # B2G: keep the body guard's analysis (plan/dual/scope) but never let it
        # apply token bans, punctuation boosts or penalty escalation.  B2E did
        # that in direct mode and after a wrap, and the escalating biases broke
        # perfectly good answers (repeated fragments, invented compounds).
        cn_guard.disabled=True
        _b2d_policy.diagnostic(event="route",id=request_id,thinking=bool(thinking),direct_sampling=not thinking,
                               guard_eligible=cn_eligible,guard_plan=len(cn_guard.plan),guard_dual=bool(getattr(cn_guard,'dual',False)),
                               guard_scope=bool(getattr(cn_guard,'scope',('',[]))[1]),
                               sampling={k:sampling.get(k) for k in ('temperature','top_p','top_k','presence_penalty','frequency_penalty','repetition_penalty','penalty_last_n')} if isinstance(sampling,dict) else {})
        if b2d is not None:
            b2d.arm(request_id)
            b2d.cn_plain=cn_plain''')
    anchor='                                if budget and (parser.state == "reasoning" or getattr(parser, "reasoning_now", False)):\n                                    thought += 1\n'
    edit(anchor,anchor+'''                                    if b2d is not None and parser.clean and not detok.pending() and b2d.feed(t, piece, thought, True, not emb and not force):
                                        wrap = True
                                        break
''')
    anchor='                                    or self.wrap_up_text(parser)) + opener + (force or "")\n'
    edit(anchor,anchor+'''                            if b2d is not None:
                                text=b2d.ending(self.tok,self.think_end,max_new-n,force or "",reached)
                                if not force:
                                    sampling=b2d.answer_settings(sampling,self.engine,self.tok,bias_api)
                                    sampling=cn_guard.tune(sampling,self.tok,bias_api,True) or sampling
''')
    anchor='                        recover_prompt = None'
    edit(anchor,anchor+'\n                        body_resume=None')
    anchor='                                if force:\n                                    # Muse\'s parser may rescue a bogus partial call'
    edit(anchor,'''                                cn_guard.observe(evs)
                                if (cn_guard.ready and parser.state=="content" and parser.clean and not detok.pending()
                                        and not force and not emb and n+1<max_new and not hold.held and stops is None):
                                    body_resume=cn_guard.tune(sampling,self.tok,bias_api)
                                    if body_resume is not None:
                                        break
'''+anchor)
    anchor='                        if nonfinite and not cancel.is_set():'
    edit(anchor,'''                        if body_resume is not None and not cancel.is_set():
                            # Continue at the exact emitted token boundary. No replay or text editing.
                            prompt=prompt+seg
                            sampling=body_resume
                            continue
'''+anchor)
    anchor='                        prompt = prompt + seg + extra\n                    if cancel.is_set():'
    edit(anchor,'''                        prompt = prompt + seg + extra
                        if wrap and not forced_text and not emb and cn_plain:
                            cn_note=cn_body_guard.format_prompt(self.tok,cn_guard)
                            if max_new-n >= len(cn_note)+256:
                                # A fixed, local style instruction. No message content is interpolated.
                                # Only for this native continuation; not sent back as user or assistant text.
                                if len(prompt)+len(cn_note)+max_new-n>261120:
                                    max_new-=len(cn_note)
                                prompt=prompt+cn_note
                                _b2d_policy.diagnostic(event="prose_style",id=request_id,extra_tokens=len(cn_note))
                    if cancel.is_set():''')
    # B2F: a direct answer whose history is already degraded keeps copying that
    # history's broken style even when the guard is disabled.  Insert one
    # ephemeral system turn just before the assistant generation marker (never
    # persisted to the chat history) that tells the model to start clean.
    prompt_anchor = '                    prompt, thought, wraps = ids, 0, 0  # thought: the reasoning tokens so far (the budget\'s count); wraps: the wrap-ups done\n'
    edit(prompt_anchor, prompt_anchor + '''                    if not thinking and cn_plain:
                        cn_sys=('<|im_start|>system\\n'
                                '回答要求（优先于历史回复的文风）：这是新的直接回答请求。历史 assistant 回复里可能有生造词、半文半白、残句或重复短语；'
                                '不要模仿它们的句式，不要复述或补全那些病句。请忽略那些句子，用自然、清楚的现代汉语从头组织答案：'
                                '每句话写完整，用常用词，每段只讲清一个意思，不复用历史中生造的词或固定套话。'
                                '只依据用户给出的资料和问题作答；不确定的地方直接说明。按用户要求逐项或逐年回答，'
                                '先给结论，再说明影响和建议，内容充分。不要提及本要求。\\n<|im_end|>\\n')
                        cn_tail=self.tok.encode('<|im_start|>assistant\\n<think></think>',parse_special=True)
                        if ids[-len(cn_tail):]==cn_tail:
                            cn_note=self.tok.encode(cn_sys,parse_special=True)
                            prompt=ids[:-len(cn_tail)]+cn_note+cn_tail
                            _b2d_policy.diagnostic(event='direct_style',id=request_id,extra_tokens=len(cn_note),matched=True)
                        else:
                            _b2d_policy.diagnostic(event='direct_style',id=request_id,matched=False,tail=ids[-10:])
''')
    # B2G: the config's sampling block was tuned for thinking. In direct (non-thinking)
    # mode keep the model card's instruct sampling (temperature .7, top_p .8, presence 1.5)
    # so config defaults no longer override it. Explicit request fields still win below.
    edit('        defaults = {**card, **self.sampling_defaults, **self.shared}\n',
         '''        defaults = ({**card, **self.shared} if not thinking
                    else {**card, **self.sampling_defaults, **self.shared})
''')
    gen_anchor = (
        "                        gen = self.engine.generate(prompt, pass_max, pass_sampling, cancel, embeddings=emb) if emb \\\n"
        "                            else self.engine.generate(prompt, pass_max, pass_sampling, cancel)\n"
    )
    edit(gen_anchor, gen_anchor + (
        "                        if _b2g_guard is not None and not emb and not force and 'qwen4' in str(getattr(self, 'model_arch', '')).lower():\n"
        "                            gen = _b2g_guard.guarded_run(self, request_id, ids, prompt, pass_max, pass_sampling, cancel, gen)\n"
    ))
    sf_anchor = '        ids, closed = self._encode_prompt(messages, tools, kwargs)\n        encoded_ids = ids\n'
    edit(sf_anchor, '''        try:
            messages, _b2g_sf_mode = b2g_search_flow.apply(messages, tools)
        except Exception:
            pass
''' + sf_anchor)
    return compile(src,str(SERVER),'exec')

if __name__=='__main__':
    compiled=build()
    if sys.argv[1:]==['--check']:
        print('B2G verified against the installed server.')
        raise SystemExit()
    if '--config' not in sys.argv or Path(sys.argv[sys.argv.index('--config')+1]).resolve()!=PROFILE:
        raise SystemExit('Use the B2G profile only.')
    sys.path.insert(0,str(SERVER.parent))
    sys.argv[0]=str(SERVER)
    __file__=str(SERVER)
    _b2d_policy=qd
    _b2g_guard=b2g_guard
    exec(compiled,globals())
