"""Styles of ``report.py``: what the three designs share (``BASE``) and each design's own type, colour and layout.

System fonts only. The dark palette and the narrow layouts are for screens; paper is always light and wide. Every colour pair is chosen for contrast in light and dark; direction is always a word and an arrow, never colour alone.
"""

BASE = r"""
*,*::before,*::after{box-sizing:border-box}
html{-webkit-text-size-adjust:100%;text-size-adjust:100%}
body{margin:0;background:var(--bg);color:var(--ink);font-family:var(--text);font-size:var(--fs,18px);line-height:1.55;overflow-wrap:break-word}
h1,h2,h3,h4,p,ul,ol,dl,dd,figure,fieldset{margin:0;padding:0} ul,ol{list-style:none} fieldset{border:0;min-width:0} legend{padding:0}
h1,h2,h3{text-wrap:balance} p,li{text-wrap:pretty}
a{color:inherit;text-decoration:underline;text-decoration-thickness:1px;text-underline-offset:.18em;text-decoration-color:var(--dim)} a:hover{text-decoration-thickness:2px;text-decoration-color:currentColor}
:focus-visible{outline:3px solid var(--accent);outline-offset:2px}
.vh{position:absolute;width:1px;height:1px;overflow:hidden;clip-path:inset(50%);white-space:nowrap}
.n,.big,output,td{font-variant-numeric:lining-nums tabular-nums} .n,.big{font-family:var(--display)}
.src,.dateline,.said,.when,.mv,.tag,.dim,.foot,.ends,.split,.aumann{color:var(--dim)}
.cases{font-size:.9em;margin-top:.4em} .cases li{padding:.15em 0;border:0!important;display:list-item} summary{cursor:pointer;width:fit-content} details[open]>summary{margin-bottom:.6em}
.alert,.notice{border-left:4px solid var(--accent);padding:.1em 0 .1em .9em;max-width:42em} .alert{border-left-style:double;border-left-width:8px;font-weight:600}
.notice+.notice,.alert+.notice{margin-top:.7em}
.yesif ul{list-style:disc;padding-left:1.2em} .yesif p+p{margin-top:.5em}
/* the 0 to 100 scale */
.ruler{width:100%} .track{position:relative;height:28px;border-bottom:2px solid var(--ink)}
.track i{position:absolute;bottom:0;width:1px;height:7px;background:var(--ink)} .track i:nth-child(5n+1){height:12px} .track i:nth-child(11){margin-left:-1px}
.track .band{position:absolute;bottom:0;height:14px;background:repeating-linear-gradient(135deg,var(--band) 0 3px,transparent 3px 6px);border:1px solid var(--band);border-bottom:0}
.track .mark{position:absolute;bottom:0;width:6px;margin-left:-3px;height:28px;background:var(--ink)}
.ends{display:grid;grid-template-columns:1fr auto 1fr;font-size:.76em;margin-top:.25em} .ends span:last-child{text-align:right}
/* the sum, written out: a number, a brace, the part's name, and why */
.terms{display:flex;align-items:flex-start;gap:0 1em} .term{flex:1 1 0;min-width:0} .term.total{flex:0 0 auto} .term .n{display:block;font-size:2.4em;line-height:1.1;font-weight:600;white-space:nowrap}
.brace{display:block;width:100%;height:13px;margin:.35em 0 .5em} .brace path{fill:none;stroke:var(--ink);stroke-width:1.5;vector-effect:non-scaling-stroke}
.term .t{display:block;font-weight:600;font-size:.92em;line-height:1.3} .term .if{display:block;font-size:.84em;line-height:1.35;margin-top:.25em;color:var(--dim)} .term .tw{font-size:.82em;line-height:1.45;margin-top:.5em}
.op{flex:none;font-family:var(--display);font-size:2em;line-height:1.3;color:var(--dim)} .eqnote{font-size:.82em;line-height:1.45;margin-top:1.3em;color:var(--dim);max-width:52em}
.one .terms{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:1.6em 1.4em} .one .is{font-weight:400;color:var(--dim);margin-right:.16em}
:target{scroll-margin-top:14px} .steps>li:target h4,.parthead:target h3{text-decoration:underline;text-decoration-thickness:3px;text-decoration-color:var(--accent);text-underline-offset:.16em}
.fact+.why,.why+.stepnote{margin-top:.45em} .stepnote{color:var(--dim);font-size:.92em}
/* a reader's own forecast comes before ours */
[hidden]{display:none!important} .compared .pull,body:not(.js) .needjs,body:not(.blind) .blindonly,.blind .seen{display:none!important}
.blind .answer,.blind .hero,.blind .top>.words,.blind .because,.blind .depends,.blind .bottomline .ans,.blind .bottomline h2,.blind .bottomline .ruler,.blind .ownfirst,.blind #how,.blind #change,.blind #unknown,.blind #market,.blind .xsec{display:none!important}
.quiet{font-family:var(--ui);font-size:15px;margin:0;padding:.35em 0;border:0;background:none;color:inherit;text-align:left;text-decoration:underline;text-decoration-color:var(--dim);text-underline-offset:.2em} .quiet:hover{background:none;color:inherit;text-decoration-color:currentColor;text-decoration-thickness:2px}
.ownfirst{margin-top:.7em;font-family:var(--ui);font-size:15px;line-height:1.4} .pull{font-size:.92em;margin-top:.8em;color:var(--dim)} .pull .quiet{display:inline;font-size:1em;padding:0}
.blindbar{border:solid var(--ink);border-width:3px 0 1px;padding:14px 0 16px;margin:26px 0;max-width:44em} .blindbar:focus{outline:0}
/* where do you disagree */
.asks>*+*{margin-top:1.7em} .ask legend{font-weight:600;line-height:1.35;margin-bottom:.4em} .ask .src{margin:0} .ask p.fact{font-size:.95em;margin-bottom:.8em} .asktitle{border-top:1px solid var(--rule);padding-top:1em}
.asktitle span{font-weight:400;color:var(--dim);font-size:.85em;margin-left:.5em}
.scale{margin-top:1.35em;display:grid;grid-template-columns:repeat(7,minmax(0,1fr));position:relative}
.scale::before{content:"";position:absolute;left:7.14%;right:7.14%;top:15px;height:2px;background:var(--rule)}
.scale label{position:relative;display:flex;flex-direction:column;align-items:center;min-height:44px;cursor:pointer;text-align:center}
.scale input{position:absolute;inset:0;width:100%;height:100%;opacity:0;margin:0;cursor:pointer}
.dot{width:32px;height:32px;display:grid;place-items:center} .dot::before{content:"";width:16px;height:16px;border-radius:50%;border:2px solid var(--ink);background:var(--bg)}
.scale label:hover .dot::before{border-width:4px} .scale input:checked+.dot::before{width:24px;height:24px;background:var(--accent);border-color:var(--ink)}
.scale input:focus-visible+.dot{outline:3px solid var(--accent);outline-offset:0;border-radius:50%}
.scale .ours .dot::after{content:"ours";position:absolute;top:-14px;font-family:var(--ui);font-size:13px;line-height:1;font-weight:600;color:var(--ink)} .dk{display:inline-block;margin-top:.7em}
.w{font-size:.72em;line-height:1.25;color:var(--dim);max-width:6em} .scale input:checked~.w{color:var(--ink);font-weight:600}
.said{font-size:.86em;margin-top:.5em} .said b{color:var(--ink)}
.chips{display:flex;flex-wrap:wrap;gap:.45em} .chip{position:relative} .chip input{position:absolute;inset:0;width:100%;height:100%;opacity:0;margin:0;cursor:pointer}
.chip span{display:block;border:1px solid var(--dim);padding:.42em .7em;font-size:.86em;line-height:1.3;border-radius:var(--rad,2px)} .chip:hover span{border-color:var(--ink);box-shadow:inset 0 0 0 1px var(--ink)}
.chip input:checked+span{background:var(--ink);color:var(--bg);border-color:var(--ink)} .chip input:focus-visible+span{outline:3px solid var(--accent);outline-offset:2px}
.own{font-size:.86em;display:flex;align-items:center;gap:.4em;flex-wrap:wrap} .own input{font:inherit;width:4.4em;padding:.36em .4em;border:1px solid var(--dim);background:var(--bg);color:var(--ink);border-radius:var(--rad,2px)}
.two{display:flex;gap:1.6em;align-items:flex-end} .two>div{display:flex;flex-direction:column} .two .n{font-size:3em;line-height:1.05} .two .we .n{color:var(--dim)} .two .t{font-size:.86em}
#gap{margin-top:.5em} #pieces{margin-top:.7em} #pieces li{display:grid;grid-template-columns:1fr auto;gap:0 .8em;font-size:.86em;line-height:1.35;padding:.5em 0;border-top:1px solid var(--rule)}
.pv{white-space:nowrap;font-weight:600} .pb{grid-column:1/-1;position:relative;height:8px;margin-top:.35em;background:linear-gradient(var(--dim),var(--dim)) 50% 0/1px 100% no-repeat}
.pb i{position:absolute;top:1px;height:6px;background:var(--ink)} .pb.up i{left:50%} .pb.down i{right:50%;background:transparent;border:1.5px solid var(--ink)}
.split{font-size:.82em;margin-top:.7em} button.main{background:var(--ink);color:var(--bg);font-weight:600;min-height:44px} button.main:hover{background:var(--accent)} #gap:focus{outline:0} .verdict .two .long{font-size:24px!important;line-height:1.1} button{font:inherit;font-size:.86em;margin-top:.8em;padding:.45em .9em;border:1px solid var(--ink);background:transparent;color:var(--ink);border-radius:var(--rad,2px);cursor:pointer} button:hover{background:var(--ink);color:var(--bg)}
.aumann{font-size:.88em;margin-top:2em;max-width:44em}
@media screen and (max-width:900px){.table>.verdict{display:contents} .score{order:-1;position:sticky;top:0;z-index:2;background:var(--bg);margin-bottom:26px} .detail{margin-top:1.6em}}
/* lists */
.changes li{display:grid;grid-template-columns:4.6em 1fr;gap:0 1em;padding:.9em 0;border-top:1px solid var(--rule)} .dir{font-weight:600;white-space:nowrap} .ev{font-weight:600;line-height:1.35} .when{font-size:.86em}
.unknowns li{padding:.75em 0;border-top:1px solid var(--rule)} .changes li:first-child,.unknowns li:first-child{border-top:0;padding-top:0}
.leftout{margin-top:1.6em;font-size:.9em} .leftout li+li{margin-top:.5em}
.mk{display:flex;gap:.8em;align-items:center} .mk .n{font-size:3em;line-height:1} .body>p+p{margin-top:.7em}
.most{margin-top:1.4em;font-weight:600} .detail[hidden]{display:none}
.stepnote{margin-top:.5em;font-size:.92em}
.funnel{margin:1.4em 0} .funnel li{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:1em;align-items:center;padding:.28em 0} .funnel .bar{display:block;height:26px;background:linear-gradient(var(--rule),var(--rule)) 0 100%/100% 1px no-repeat} .funnel i{display:block;height:100%;background:var(--ink)} .funnel li:last-child i{background:var(--hl,var(--accent))} .funnel .lab{line-height:1.3;font-size:.92em}
/* for experts */
.xbody{font:15px/1.5 "Segoe UI",system-ui,-apple-system,Arial,sans-serif;padding:.4em 0 1em} .xbody h3{font:600 1.05em/1.4 "Segoe UI",system-ui,Arial,sans-serif;margin:1.6em 0 .4em} .xbody p{max-width:52em} .xbody p+p{margin-top:.4em}
.xbody svg{width:100%;height:auto;display:block;margin:.8em 0} .xbody svg text{font:11px "Segoe UI",system-ui,Arial,sans-serif;fill:var(--dim)} .gl{stroke:var(--rule)} .wh{fill:var(--ink)} .wm{fill:var(--dim)}
.xq output{font-size:1.5em;font-weight:600} .xq button{margin:0 0 0 1em} .xitem,.xbody>.xrow{border-top:1px solid var(--rule);padding:.7em 0;margin-top:.7em}
.xrow label{display:inline-block;min-width:11em} .xrow input[type=range]{width:min(22em,100%);vertical-align:middle;accent-color:var(--accent)} .xrow .dim{display:block;font-size:.88em}
.checks li{padding:.15em 0;overflow-wrap:anywhere} .xbody dl>div{display:grid;grid-template-columns:12em minmax(0,1fr);gap:0 1em;padding:.25em 0} .xbody dt{color:var(--dim)} .xbody dd,.xitem p{overflow-wrap:anywhere} .xbody dl+p{margin-top:1em}
@media screen and (max-width:720px){
 .xbody dl>div{grid-template-columns:1fr} .funnel li{grid-template-columns:1fr;gap:.2em} .funnel .bar{height:18px}
 .w{position:absolute;top:32px;width:max-content;max-width:none;opacity:0} .scale label:first-child .w,.scale label:last-child .w,.scale input:checked~.w{opacity:1}
 .scale label:first-child .w{left:0} .scale label:last-child .w{right:0} .scale{padding-bottom:6px}
 .scale:has(label:nth-child(2) input:checked) label:first-child .w,.scale:has(label:nth-child(3) input:checked) label:first-child .w,.scale:has(label:nth-child(5) input:checked) label:last-child .w,.scale:has(label:nth-child(6) input:checked) label:last-child .w{opacity:0}
 .many .terms{display:grid;grid-template-columns:1.5em minmax(0,1fr);gap:1.1em .2em} .many .term{grid-column:2} .op{grid-column:1;text-align:left;padding:0!important} .many .op+.term .n{width:max-content} .many .total{border-top:1px solid var(--ink);padding-top:.5em}
 .one .terms{grid-template-columns:minmax(0,1fr);gap:1.2em} .brace{width:5.5em}
}
@media print{
 :root{color-scheme:light} body{font-size:10.5pt} a{text-decoration:none} .src,.dateline,.mv,.tag,.said,.w,.foot{font-size:8.5pt!important} .xsec:not(:has(details[open])),.verdict,#again,.own,.ownfirst,.pull,.blindbar button{display:none!important}
 .one .terms{grid-template-columns:repeat(4,minmax(0,1fr))}
 .steps li,.changes li,.unknowns li,.ask,tr,.eq,.ruler,.funnel{break-inside:avoid} h2,h3,h4,.parthead{break-after:avoid}
 *{-webkit-print-color-adjust:exact;print-color-adjust:exact} @page{margin:16mm 15mm}
}
"""

BROADSHEET = r"""
:root{--bg:#fff;--ink:#16181b;--dim:#5a6068;--rule:#cfd3d8;--band:#7f9bb8;--accent:#1f5c99;--display:"Iowan Old Style","Sitka Banner","Sitka Text","Palatino Linotype",Palatino,Georgia,serif;--text:Charter,"Bitstream Charter","Sitka Text",Cambria,Georgia,serif;--ui:"Segoe UI",system-ui,-apple-system,"Helvetica Neue",Arial,sans-serif;--fs:19px}
body{font-variant-numeric:lining-nums}
@media screen and (prefers-color-scheme:dark){:root{--bg:#131519;--ink:#e9e7e2;--dim:#a2a7ae;--rule:#3a3f46;--band:#5f7f9f;--accent:#8fbbe8}}
main{max-width:1080px;margin:0 auto;padding:28px 40px 80px;--g:200px}
.src,.dateline,.ends,.said,.mv,.tag,.chips,.dk,.own,.w,.split,.foot,summary,button,.when,.two .t,#pieces{font-family:var(--ui)}
.top{border-top:6px solid var(--ink);padding-top:12px} .dateline{font-size:14px;display:flex;justify-content:space-between;gap:1em;flex-wrap:wrap;border-bottom:1px solid var(--ink);padding-bottom:9px}
h1{font-family:var(--display);font-weight:600;font-size:clamp(31px,4.7vw,54px);line-height:1.1;letter-spacing:-.012em;margin:36px 0 24px;max-width:19em}
.notice{font-size:.92em}
.answer{display:grid;grid-template-columns:auto 1fr;gap:44px;align-items:center;margin:38px 0 34px} .answer .big{font-size:clamp(104px,17vw,190px);line-height:.8;letter-spacing:-.045em;font-weight:600}
.words{font-family:var(--display);font-size:clamp(25px,3vw,35px);line-height:1.2;font-weight:600} .because{margin-top:.55em;font-size:1.1em;line-height:1.5;max-width:31em}
.depends{border-top:1px solid var(--ink);padding-top:14px;display:grid;grid-template-columns:var(--g) 1fr;gap:0 40px} .depends h2{font-family:var(--ui);font-size:15px;line-height:1.35;font-weight:600;grid-row:1/3} .depends p{font-size:.92em;margin-top:.9em;max-width:40em}
.yesif{margin:24px 0 0 calc(var(--g) + 40px);font-size:.92em;max-width:40em} summary{font-size:15px;text-decoration:underline;text-underline-offset:.2em}
.sec{margin-top:72px} .sec>h2{font-family:var(--display);font-weight:600;font-size:clamp(29px,3.6vw,40px);line-height:1.12;letter-spacing:-.01em;border-top:3px solid var(--ink);padding-top:13px;margin-bottom:26px}
.body{padding-left:calc(var(--g) + 40px)} .body>*{max-width:36em}
.steps,.eq,.combine,.parthead,.body>.table{margin-left:calc(-1*var(--g) - 40px);max-width:none!important} .combine{padding-left:calc(var(--g) + 40px)} .combine{max-width:none!important;padding-right:calc(100% - var(--g) - 40px - 36em);font-size:1.05em}
.steps>li{display:grid;grid-template-columns:var(--g) minmax(0,36em);gap:0 40px;padding:24px 0;border-top:1px solid var(--rule)} .steps>li:first-child{border-top:0;padding-top:0}
.run{text-align:right;font-size:33px;line-height:1.05;white-space:nowrap} .run .n{font-weight:600} .run .was{font-weight:400;color:var(--dim)} .run .arr{font-family:var(--ui);font-size:.6em;color:var(--dim);vertical-align:.14em} .mv{display:block;font-size:14px;line-height:1.4;margin-top:7px} .run .n:only-child,.first .run .n{white-space:normal}
h4{font-family:var(--display);font-size:1.3em;line-height:1.22;font-weight:600;margin-bottom:.32em} h4 .num{font-weight:400;color:var(--dim)} .src{font-size:14px;line-height:1.45;margin-top:.7em} .src b{color:var(--ink)} .tag{font-size:13px;font-weight:400;border:1px solid var(--dim);padding:.12em .5em;margin-left:.4em;white-space:nowrap;vertical-align:.18em;display:inline-block}
.steps>.last{border-top:3px double var(--ink);align-items:center;padding:16px 0} .last .run{font-size:52px} .last h4{margin:0}
.parthead{padding:26px 0 24px calc(var(--g) + 40px);border-top:1px solid var(--ink);margin-top:26px} .parthead h3{font-family:var(--display);font-size:1.6em;line-height:1.18;font-weight:600} .parthead .k{display:block;font-family:var(--ui);font-size:14px;font-weight:400;color:var(--dim);margin-bottom:.35em} .parthead p{max-width:36em;margin-top:.35em} .given{color:var(--dim)} .eq+.parthead{border-top:0;margin-top:6px}
.eq{border:solid var(--ink);border-width:1px 0;padding:22px 0;margin-top:30px!important;margin-bottom:8px} .many .terms{gap:0 22px} .many .term .n{font-size:92px;line-height:.95;letter-spacing:-.035em} .op{font-size:54px;line-height:88px} .one .term .n{font-size:58px;line-height:1;letter-spacing:-.025em} .term .t,.term .if,.eqnote{font-family:var(--ui)} .term .t{font-size:17px} .term .if{font-size:15px} .term .tw{font-size:17px;line-height:1.45} .total .brace path{stroke-width:3} .eqnote{font-size:15px}
.table{display:grid;grid-template-columns:var(--g) minmax(0,40em);gap:0 40px;margin-top:28px} .verdict{order:-1;position:sticky;top:20px;align-self:start;border-top:1px solid var(--ink);padding-top:12px} .verdict .two{gap:18px;justify-content:space-between} .verdict .two .n{font-size:46px;font-weight:600;letter-spacing:-.03em} #gap{line-height:1.42;font-size:.86em;font-family:var(--ui)} #pieces li{grid-template-columns:1fr} .body>.most{margin-top:8px}
.ask legend{font-size:1.02em} .ask .num{color:var(--dim);font-weight:400} .asktitle{font-family:var(--display);font-size:1.3em}
.changes li,.unknowns li{padding:1em 0} .dir{font-family:var(--ui);font-size:15px;line-height:1.9} .mk .n{font-size:76px;font-weight:600;letter-spacing:-.03em} .xsec>details{margin:0} .xsec{border-top:1px solid var(--rule);padding-top:20px} .foot{border-top:1px solid var(--ink);margin-top:72px;padding-top:12px;font-size:14px}
@media screen and (max-width:900px){main{--g:150px;padding:22px 28px 60px} .run{font-size:26px} .table{grid-template-columns:1fr} .score{border:solid var(--ink);border-width:1px 0;padding:10px 0 12px}}
@media screen and (max-width:720px){:root{--fs:18px} main{padding:14px 20px 48px;--g:0px} h1{margin:24px 0 20px} .answer{grid-template-columns:1fr;gap:20px;margin:28px 0} .depends,.steps>li{grid-template-columns:minmax(0,1fr)} .depends h2{margin-bottom:12px} .yesif{margin-left:0} .body,.combine,.parthead{padding-left:0;padding-right:0} .steps,.eq,.combine,.parthead,.body>.table{margin-left:0}
 .sec{margin-top:52px} .run{text-align:left;font-size:32px;display:flex;align-items:baseline;gap:.35em;margin-bottom:.45em;white-space:normal} .mv{margin:0 0 0 .3em} .steps>.last{grid-template-columns:auto 1fr;gap:0 16px} .last .run{margin:0} .many .terms{gap:1.5em .2em} .many .term .n{font-size:68px} .many .op{font-size:38px;line-height:68px} .many .total .n{font-size:84px} .one .term .n{font-size:50px} .verdict .two .n{font-size:44px} .score #gap{font-size:.86em}}
@media print{main{max-width:none;padding:0;--g:118px} h1{font-size:25pt;margin:18pt 0 14pt} .answer{gap:22pt;margin:18pt 0} .answer .big{font-size:82pt} .words{font-size:16pt} .depends,.steps>li{gap:0 22px} .body,.combine,.parthead{padding-left:140px} .steps,.eq,.combine,.parthead,.body>.table{margin-left:-140px} .combine{padding-right:0} .yesif{margin-left:140px} .sec{margin-top:24pt} .sec>h2{font-size:19pt;margin-bottom:12pt} .run{font-size:15pt} .last .run{font-size:24pt} .steps>li{padding:10pt 0} .many .term .n{font-size:38pt} .op{font-size:22pt;line-height:36pt} .one .term .n{font-size:24pt} .term .t,.term .if,.eqnote{font-size:9pt} .term .tw{font-size:9.5pt} .term{break-inside:avoid} .table{grid-template-columns:1fr;padding-left:140px;margin-top:10pt} .mk .n{font-size:34pt} .foot{margin-top:24pt}}
"""

PATH = r"""
:root{--bg:#fff;--ink:#0d0d0d;--dim:#595959;--rule:#d9d9d9;--band:#8a8a8a;--accent:#0d0d0d;--hl:#ffd400;--hlink:#0d0d0d;--display:Bahnschrift,"DIN Alternate","Avenir Next","Helvetica Neue",Arial,sans-serif;--text:"Segoe UI Variable Text","Segoe UI",system-ui,-apple-system,"Helvetica Neue",Arial,sans-serif;--fs:18px}
@media screen and (prefers-color-scheme:dark){:root{--bg:#101112;--ink:#f3f3f1;--dim:#a9a9a6;--rule:#36383a;--band:#8b8d8f;--accent:#ffd400}}
main{max-width:1120px;margin:0 auto;padding:36px 40px 80px}
.dateline{font-size:14px;display:flex;gap:1.4em;flex-wrap:wrap} .dateline span:first-child{color:var(--ink);font-weight:600}
h1{font-family:var(--display);font-weight:600;font-size:clamp(28px,3.7vw,44px);line-height:1.14;max-width:23em;margin:18px 0 22px;letter-spacing:-.005em}
.notice{font-size:.94em}
.hero{margin:56px 0 30px} .flag{--w:0px;position:relative;height:150px;margin-bottom:-28px} .flag .big{position:absolute;bottom:28px;left:calc(var(--x)*1%);background:var(--hl);color:var(--hlink);font-size:clamp(76px,11vw,128px);line-height:1;padding:.06em .16em .02em .14em;font-weight:700;border-left:6px solid var(--ink);margin-left:-3px} .right .flag .big{left:auto;right:calc(100% - var(--x)*1%);border-left:0;border-right:6px solid var(--ink);margin:0 -3px 0 0}
.hero .track{height:46px;border-bottom-width:3px} .hero .mark{height:46px} .hero .band{height:20px}
.words{font-family:var(--display);font-size:clamp(25px,3.1vw,36px);line-height:1.2;font-weight:600} .because{font-size:1.14em;line-height:1.5;margin-top:.5em;max-width:37em} .top .depends{margin-top:1.5em;max-width:46em;font-size:.94em} .yesif{margin-top:1.2em;font-size:.94em;max-width:46em} summary{font-weight:600}
summary::marker{color:var(--dim)}
.sec{margin-top:88px} .sec>h2{font-family:var(--display);font-weight:600;font-size:clamp(29px,3.7vw,44px);line-height:1.1;margin-bottom:26px} .body>*{max-width:44em} .body>.steps,.body>.table,.body>.eq,.body>.parthead,.body>.funnel{max-width:none}
.steps>li{display:grid;grid-template-columns:minmax(0,47fr) minmax(0,53fr);gap:0 52px} .chart{position:relative} .chart i{position:absolute;top:0;bottom:0;width:1px;background:var(--rule)} .chart b{z-index:1}
.axis .chart{height:30px;font-size:13px;color:var(--dim)} .axis span{position:absolute;transform:translateX(-50%)} .axis span:first-child{transform:none} .axis span:last-child{transform:translateX(-100%)}
.chart .v{position:absolute;top:22px;bottom:-22px;width:6px;margin-left:-3px;background:var(--ink)} .chart .h{position:absolute;top:19px;height:6px;background:var(--ink)} .chart .d{position:absolute;top:10px;width:24px;height:24px;margin-left:-12px;border-radius:50%;background:var(--bg);border:6px solid var(--ink)} .chart.end .v{display:none} .chart.end .d{background:var(--hl);width:34px;height:34px;top:5px;margin-left:-17px}
.txt{padding-bottom:38px} .run{font-size:33px;line-height:1.3;min-height:43px;font-family:var(--display)} .run .n{font-weight:600} .run .was{color:var(--dim);font-weight:400} .run .arr{color:var(--dim)} .hl{background:var(--hl);color:var(--hlink);padding:0 .22em} .mv{font-family:var(--text);font-size:15px;margin-left:.5em;white-space:nowrap}
h4{font-size:1.14em;line-height:1.3;font-weight:650;margin:.1em 0 .35em} .txt p+p{margin-top:.45em} .why{padding-left:.9em;border-left:3px solid var(--rule)} .src{font-size:14px;line-height:1.5;margin-top:.8em!important} .src b{color:var(--ink)} .tag{font-size:13px;font-weight:400;border-bottom:2px dotted var(--dim);margin-left:.4em;white-space:nowrap}
.last .txt{padding-bottom:0} .last .run{font-size:44px;line-height:1}
.parthead{margin:52px 0 20px;border-top:6px solid var(--ink);padding-top:14px} .parthead h3{font-family:var(--display);font-size:1.6em;font-weight:600;line-height:1.2} .parthead .k{color:var(--dim);font-weight:400;margin-right:.4em} .parthead p{margin-top:.3em;max-width:44em} .given{color:var(--dim)}
.combine{font-size:1.1em} .term .n{font-size:46px} .op{line-height:52px} .eq{margin-top:1.6em} .total .n{background:var(--hl);color:var(--hlink);padding:0 .15em;width:max-content} .funnel .lab b{font-family:var(--display);font-size:1.4em} .funnel i{outline:1px solid var(--ink)}
.table{display:grid;grid-template-columns:minmax(0,1fr) 340px;gap:0 60px;margin-top:28px} .verdict{position:sticky;top:20px;align-self:start;border:3px solid var(--ink);padding:18px 20px 20px} .verdict .you .n{background:var(--hl);color:var(--hlink);padding:0 .12em;font-weight:700} .verdict .two .n{font-size:58px;font-weight:600;line-height:1.1}
.scale input:checked+.dot::before{background:var(--hl);border-color:var(--ink);border-width:3px} .ask .num{display:inline-block;min-width:1.5em;color:var(--dim)} .asktitle{font-family:var(--display);font-size:1.3em;border-top-width:3px;border-color:var(--ink)}
.changes li{grid-template-columns:6em 1fr;border-top-width:1px} .dir{font-family:var(--display);font-size:1.1em} .mk .n{background:var(--ink);color:var(--bg);font-size:64px;font-weight:600;padding:.02em .16em} .xsec{border-top:3px solid var(--ink);padding-top:18px} .foot{margin-top:80px;font-size:14px;border-top:1px solid var(--rule);padding-top:14px}
@media screen and (max-width:900px){.table{grid-template-columns:1fr} .score{border:3px solid var(--ink);padding:10px 14px 12px}}
@media screen and (max-width:720px){:root{--fs:17px} main{padding:20px 20px 48px} .hero{margin-top:36px} .flag{height:116px} .ends{font-size:13px} .sec{margin-top:60px} .steps>li{grid-template-columns:104px minmax(0,1fr);gap:0 20px} .axis .chart{font-size:11px;height:24px} .axis span:not(:first-child):not(:last-child){display:none} .run{font-size:28px;line-height:1.35} .mv{margin-left:.3em;font-size:14px} .chart .d{width:20px;height:20px;margin-left:-10px;border-width:5px;top:9px} .chart .v{width:5px;margin-left:-2.5px;top:19px;bottom:-19px} .chart .h{height:5px;top:16.5px} .chart.end .d{width:28px;height:28px;margin-left:-14px;top:5px} .last .run{font-size:36px} .verdict .two .n{font-size:40px} .score #gap{font-size:.9em} .parthead .k{display:block;font-size:.72em} .term .n{font-size:36px} .op{line-height:1} .changes li{grid-template-columns:1fr}}
@media print{main{max-width:none;padding:0} h1{font-size:22pt;margin:8pt 0 12pt} .steps>li{grid-template-columns:34% 1fr;gap:0 24px} .txt{padding-bottom:16px} .run{font-size:17pt} .last .run{font-size:22pt} .sec{margin-top:24pt} .sec>h2{font-size:20pt;margin-bottom:10pt} .hero{margin:14pt 0} .flag{height:112px} .flag .big{font-size:62pt} .words{font-size:17pt} .term .n{font-size:24pt} .op{line-height:28pt} .parthead{margin-top:22pt} .table{grid-template-columns:1fr;margin-top:10pt} .foot{margin-top:24pt}}
"""

BRIEF = r"""
:root{--bg:#fff;--desk:#e7ebe9;--ink:#1a211e;--dim:#56605b;--rule:#c9d1cd;--band:#7fa795;--accent:#0b5d45;--display:"Gill Sans Nova","Gill Sans","Segoe UI Variable Display","Segoe UI",system-ui,sans-serif;--text:"Gill Sans Nova","Gill Sans","Segoe UI Variable Text","Segoe UI",system-ui,sans-serif;--fs:16.5px}
@media screen and (prefers-color-scheme:dark){:root{--bg:#1a1f1d;--desk:#101312;--ink:#e8ece9;--dim:#a3ada8;--rule:#3b4440;--band:#5f8a78;--accent:#7fcbb0}}
body{background:var(--desk);counter-reset:s} main{background:var(--bg);max-width:1000px;margin:36px auto;padding:52px 64px 48px;box-shadow:0 1px 3px rgb(0 0 0/.18)}
.kind{color:var(--accent);font-weight:600;font-size:1.05em} h1{font-family:var(--display);font-weight:600;font-size:clamp(25px,2.9vw,34px);line-height:1.2;margin:6px 0 10px;max-width:24em} .dateline{font-size:14px;display:flex;flex-direction:row-reverse;justify-content:flex-end;gap:.4em;margin-bottom:20px} .dateline span:last-child::after{content:""} .dateline span:first-child{display:none} .notice{font-size:.95em;max-width:none}
.sec{border-top:2px solid var(--accent);margin-top:26px;padding-top:12px;display:grid;grid-template-columns:172px minmax(0,1fr);gap:0 28px;counter-increment:s} .sec>h2{font-family:var(--display);font-size:18px;line-height:1.3;font-weight:600;color:var(--accent);padding-left:1.5em;text-indent:-1.5em} .sec>h2::before{content:counter(s);display:inline-block;width:1.5em;text-indent:0}
.body{line-height:1.5} .ans{display:flex;align-items:center;gap:20px} .ans .big{font-size:72px;line-height:.95;font-weight:600;letter-spacing:-.02em} .ans .words{font-size:23px;line-height:1.25;font-weight:600} .because{margin-top:.6em!important} .depends{font-size:.94em} .bottomline .ruler{margin:14px 0 14px;max-width:none} .yesif{font-size:.94em} summary{color:var(--accent);font-weight:600}
table{border-collapse:collapse;width:100%;margin-top:4px} th{font-size:13px;line-height:1.3;font-weight:600;text-align:left;vertical-align:bottom;color:var(--dim);padding:0 10px 7px 0;border-bottom:1px solid var(--ink)} td{vertical-align:top;padding:11px 10px 11px 0;border-bottom:1px solid var(--rule)} td.num{width:24px;color:var(--dim)} td.eff{width:122px;white-space:nowrap} td.wo{width:104px;padding-right:0} th:last-child{padding-right:0} td p{margin-top:.2em} .eff .n{font-size:19px;font-weight:600;line-height:1.3} .eff .was{font-weight:400;color:var(--dim)} .arr{color:var(--dim)} .mv{display:block;font-size:13.5px} .src{font-size:13.5px} .wo .lab{display:none} .wo{font-size:17px;line-height:1.5} .tag{font-size:13.5px;margin-left:.3em} .tag::before{content:"("} .tag::after{content:")"}
tr.last td{border-bottom:2px solid var(--ink);border-top:1px solid var(--ink)} tr.last .eff .n{font-size:26px} tr.last td{vertical-align:middle}
.eq{background:color-mix(in srgb,var(--accent) 8%,transparent);padding:14px 18px;margin:16px 0 6px} .terms{gap:0 12px} .one .terms{gap:14px} .term .n{font-size:32px} .op{font-size:26px;line-height:38px} .term .t{font-size:14px} .term .tw,.eqnote{font-size:13px}
.parthead{margin:26px 0 10px} .parthead h3{font-size:1.16em;line-height:1.3;font-weight:600} .parthead .k{color:var(--accent);margin-right:.35em} .given{color:var(--dim)}
.table{display:grid;grid-template-columns:minmax(0,1fr) 230px;gap:0 32px;margin-top:20px} .verdict{position:sticky;top:16px;align-self:start;background:color-mix(in srgb,var(--accent) 8%,var(--bg));padding:14px 16px} .verdict .two .n{font-size:42px;font-weight:600} .asks>*+*{margin-top:1.3em} .ask .num{color:var(--dim)} .w{font-size:12px}
.changes li,.unknowns li{padding:.6em 0} .changes li{grid-template-columns:4.4em 1fr} .mk .n{font-size:44px;font-weight:600} .xsec{display:block;counter-increment:none;border-top:1px solid var(--rule)} .foot{border-top:1px solid var(--rule);margin-top:26px;padding-top:12px;font-size:13.5px} .aumann{margin-top:1.4em}
@media screen and (max-width:900px){.table{grid-template-columns:1fr} .score{background:color-mix(in srgb,var(--accent) 8%,var(--bg));padding:10px 16px 12px}}
@media screen and (max-width:1000px){main{margin:0;box-shadow:none;max-width:none;padding:28px 32px} body{background:var(--bg)}}
@media screen and (max-width:820px){.sec{display:block} .sec>h2{margin-bottom:12px;font-size:21px}}
@media screen and (max-width:720px){:root{--fs:17px} main{padding:18px 20px 40px} .ans .words{font-size:20px} .ans .big{font-size:62px} .ans{gap:14px} thead{display:none} table,tbody,tr,td{display:block;width:auto!important} tr{border-bottom:1px solid var(--rule);padding:14px 0;position:relative} td{border:0!important;padding:0!important} td.num{display:none} td.eff{margin-top:.5em} .eff .mv{display:inline;margin-left:.5em} .wo .lab{display:inline;color:var(--dim)} .wo{font-size:.94em} tr.last{display:flex;justify-content:space-between;align-items:baseline;border-bottom:2px solid var(--ink)} tr.last .wo{display:none} tr.last td.eff{margin:0} .term .n{font-size:27px}}
@media print{:root{--fs:10pt} body{background:#fff;font-size:10pt} main{box-shadow:none;margin:0;padding:0;max-width:none} .sec{margin-top:13pt;grid-template-columns:112px minmax(0,1fr);gap:0 18px} .sec>h2{font-size:12pt} td{padding-top:6px;padding-bottom:6px} .table{grid-template-columns:1fr} .asks>*+*{margin-top:.9em} .ans .big{font-size:42pt} h1{font-size:18pt}}
"""

DESIGN_CSS = {"broadsheet": BROADSHEET, "path": PATH, "brief": BRIEF}
