const fs=require("fs"),path=require("path"),url=require("url")
const child=require("child_process").spawn("C:/Program Files/Google/Chrome/Application/chrome.exe",["--headless=new","--no-first-run","--disable-background-networking","--disable-gpu","--disable-extensions","--user-data-dir="+path.resolve("test-profile"),"--remote-debugging-pipe","about:blank"],{stdio:["ignore","ignore","ignore","pipe","pipe"],windowsHide:true})
let seq=0,buf="",pending={},sid,errors=[]
child.stdio[4].setEncoding("utf8").on("data",s=>{
 let parts=(buf+s).split("\0");buf=parts.pop()
 for(let str of parts){
 let o=JSON.parse(str)
 if(o.id) pending[o.id](o.result||o.error)
 if(o.method=="Runtime.exceptionThrown"||o.method=="Log.entryAdded"&&o.params.entry.level=="error"||o.method=="Runtime.consoleAPICalled"&&o.params.type=="error")errors.push(JSON.stringify(o).slice(0,380))
 }
})
function send(method,params={}){return new Promise(r=>{pending[++seq]=r;child.stdio[3].write(JSON.stringify({id:seq,sessionId:sid,method,params})+"\0")})}
const wait=ms=>new Promise(r=>setTimeout(r,ms))
const run=async expression=>{let r=await send("Runtime.evaluate",{expression,returnByValue:true});if(r.exceptionDetails)throw Error(r.exceptionDetails.exception.description);return r.result.value}
;(async()=>{
 let targetId=(await send("Target.getTargets")).targetInfos.find(t=>t.type=="page").targetId
 sid=(await send("Target.attachToTarget",{targetId,flatten:true})).sessionId
 for(let api of ["Page","Runtime","Log"])await send(api+".enable")
 await send("Emulation.setDeviceMetricsOverride",{width:1100,height:880,deviceScaleFactor:1,mobile:false})
 for(let file of process.argv.slice(2)){
 errors=[]
 await send("Page.navigate",{url:url.pathToFileURL(path.resolve(file)).href})
 await wait(750)
 console.log(file,await run("document.title"),errors.slice(0,3))
 if(file.startsWith(".."))continue
 for(let i=0;i<4;i++){
 await run("document.querySelectorAll('nav button')["+i+"].click()")
 await wait(220)
 let x=await run("canvas.toDataURL()")
 await wait(340)
 console.log(i,x!==await run("canvas.toDataURL()"),await run("stats.textContent"))
 if(i==0||i==3)fs.writeFileSync("screen"+i+".png",Buffer.from((await send("Page.captureScreenshot")).data,"base64"))
 }
 console.log(await run("playBtn.click();let before=idx;nextBtn.click();let moved=idx!=before;document.querySelector('#front').click();[playing,moved,angle]"),errors.slice(0,4))
 }
})().catch(console.error).finally(()=>{sid=undefined;send("Browser.close")})
