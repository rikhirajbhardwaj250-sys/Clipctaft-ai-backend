import express from "express";
import cors from "cors";
import multer from "multer";
import os from "node:os";
import path from "node:path";
import fs from "node:fs/promises";
import { createReadStream } from "node:fs";
import { randomUUID } from "node:crypto";
import { promisify } from "node:util";
import { execFile } from "node:child_process";
import { GoogleGenAI, createUserContent, createPartFromUri } from "@google/genai";
import admin from "firebase-admin";

const app = express();
const PORT = process.env.PORT || 10000;
const PROJECT_ID = process.env.FIREBASE_PROJECT_ID || "clipcraft-shorts-ai";
const GEMINI_MODEL = process.env.GEMINI_MODEL || "gemini-3.8-flash";
const MAX_UPLOAD = 500 * 1024 * 1024;
const OUTPUT_MAX = 59.5;
const execFileAsync = promisify(execFile);

app.use(cors({
  origin: process.env.CORS_ORIGIN ? process.env.CORS_ORIGIN.split(",").map(x=>x.trim()) : true,
  methods: ["GET","POST","OPTIONS"],
  allowedHeaders: ["Content-Type","Authorization"]
}));
app.use(express.json({limit:"2mb"}));

const upload = multer({
  dest: os.tmpdir(),
  limits: { fileSize: MAX_UPLOAD, files: 1 },
  fileFilter: (_req,file,cb) => {
    if (!file.mimetype.startsWith("video/")) return cb(new Error("Please upload a video file."));
    cb(null,true);
  }
});

let firebaseReady = false;
try {
  if (process.env.FIREBASE_SERVICE_ACCOUNT_JSON) {
    const serviceAccount = JSON.parse(process.env.FIREBASE_SERVICE_ACCOUNT_JSON);
    admin.initializeApp({ credential: admin.credential.cert(serviceAccount), projectId: PROJECT_ID });
    firebaseReady = true;
  } else {
    console.warn("FIREBASE_SERVICE_ACCOUNT_JSON is missing; protected endpoints will reject requests.");
  }
} catch (e) {
  console.error("Firebase Admin initialization failed:", e.message);
}

const ai = process.env.GEMINI_API_KEY ? new GoogleGenAI({apiKey:process.env.GEMINI_API_KEY}) : null;

async function requireUser(req,res,next) {
  try {
    if (!firebaseReady) return res.status(503).json({error:"Firebase Admin is not configured on the backend yet."});
    const header = req.headers.authorization || "";
    const token = header.startsWith("Bearer ") ? header.slice(7) : "";
    if (!token) return res.status(401).json({error:"Please sign in to use AI editing."});
    req.user = await admin.auth().verifyIdToken(token);
    next();
  } catch {
    return res.status(401).json({error:"Your login session is invalid or expired. Please log in again."});
  }
}

app.get("/api/health", (_req,res) => res.json({
  ok:true, service:"ClipCraft Shorts AI API",
  geminiConfigured:Boolean(ai), firebaseConfigured:firebaseReady
}));

function safeParseJson(text) {
  const cleaned = String(text||"").replace(/^```(?:json)?\s*/i,"").replace(/\s*```$/,"").trim();
  return JSON.parse(cleaned);
}
function validatePlan(plan, duration) {
  if(!Number.isFinite(duration)||duration<=0) throw new Error("A valid source video duration is required.");
  if(!plan||!Array.isArray(plan.segments)||!plan.segments.length) throw new Error("AI returned no usable video segments.");
  const segments=[];
  for(const s of plan.segments.slice(0,12)){
    let start=Number(s.start),end=Number(s.end);
    if(!Number.isFinite(start)||!Number.isFinite(end)) throw new Error("AI returned invalid segment timestamps.");
    start=Math.max(0,Math.min(duration,start)); end=Math.max(0,Math.min(duration,end));
    if(end-start<0.5) continue;
    segments.push({start:Number(start.toFixed(2)),end:Number(end.toFixed(2)),reason:String(s.reason||"Highlight").slice(0,180)});
  }
  if(!segments.length) throw new Error("AI returned timestamps that do not contain a usable clip. Please analyze the video again.");
  let remaining=OUTPUT_MAX; const clipped=[];
  for(const s of segments){
    if(remaining<=0) break;
    const len=Math.min(s.end-s.start,remaining);
    if(len>=0.5) clipped.push({...s,end:Number((s.start+len).toFixed(2))});
    remaining-=len;
  }
  if(!clipped.length) throw new Error("AI could not create a Short from the selected timestamps.");
  plan.segments=clipped;
  plan.captions=Array.isArray(plan.captions)?plan.captions.slice(0,250).map(c=>({
    start:Math.max(0,Math.min(duration,Number(c.start)||0)),
    end:Math.max(0,Math.min(duration,Number(c.end)||0)),
    text:String(c.text||"").slice(0,120)
  })).filter(c=>c.text&&c.end>c.start):[];
  plan.title=String(plan.title||"Your Short").slice(0,100);
  plan.hook=String(plan.hook||"").slice(0,220);
  plan.totalDuration=Number(plan.segments.reduce((n,s)=>n+s.end-s.start,0).toFixed(2));
  return plan;
}
async function deleteGeminiFile(name) {
  if (!name || !ai) return;
  try { await ai.files.delete({name}); } catch (e) { console.warn("Gemini temp file cleanup:",e.message); }
}
async function waitForGeminiFile(file) {
  let current=file;
  for (let i=0;i<36;i++) {
    const state=String(current.state||"").toUpperCase();
    if (state.includes("ACTIVE")) return current;
    if (state.includes("FAILED")) throw new Error("Gemini could not process this video. Try a smaller MP4.");
    await new Promise(r=>setTimeout(r,5000));
    current=await ai.files.get({name:current.name});
  }
  throw new Error("Video analysis took too long. Try again with a shorter video.");
}

app.post("/api/analyze", requireUser, upload.single("video"), async (req,res)=>{
  const localPath=req.file?.path;
  let geminiFile;
  try {
    if (!ai) return res.status(503).json({error:"Gemini API key is not configured on the backend."});
    if (!req.file) return res.status(400).json({error:"Video file is required."});
    const duration=Number(req.body.duration);
    if (!Number.isFinite(duration) || duration<=0 || duration>180) return res.status(400).json({error:"Video duration must be between 1 and 180 seconds."});
    const style=String(req.body.style||"Cinematic").slice(0,40);
    const options=JSON.parse(req.body.options||"{}");
    geminiFile=await ai.files.upload({file:localPath,config:{mimeType:req.file.mimetype}});
    geminiFile=await waitForGeminiFile(geminiFile);
    const prompt=`You are a professional vertical YouTube Shorts editor. Analyse this source video (duration ${duration} seconds) and create a factual edit plan. Style: ${style}. Editing options: ${JSON.stringify(options)}.
Return ONLY valid JSON matching this shape:
{"title":"short title","hook":"one concise opening hook","segments":[{"start":0.0,"end":8.0,"reason":"why this moment is worth keeping"}],"captions":[{"start":0.0,"end":2.0,"text":"spoken words or short accurate caption"}]}
Rules: choose 2 to 8 strongest continuous source segments; all timestamps must refer to the original video; start >=0 and end <=${duration}; no invented events or words; combined segment duration 20 to 58 seconds where possible, but if source is shorter, use the best available footage; captions must be short, accurately reflect audible speech, and have source timestamps; if speech is unclear, omit caption rather than invent it; prioritize a strong opening, coherent flow and ending; do not include copyrighted lyrics.`;
    const result=await ai.models.generateContent({
      model:GEMINI_MODEL,
      contents:createUserContent([createPartFromUri(geminiFile.uri,geminiFile.mimeType),prompt]),
      config:{responseMimeType:"application/json"}
    });
    const plan=validatePlan(safeParseJson(result.text),duration);
    return res.json({ok:true,plan});
  } catch(e) {
    console.error("Analyze failed:",e);
    return res.status(500).json({error:e.message||"Video analysis failed."});
  } finally {
    await deleteGeminiFile(geminiFile?.name);
    if(localPath) await fs.rm(localPath,{force:true}).catch(()=>{});
  }
});

function assTime(sec) {
  sec=Math.max(0,sec); const h=Math.floor(sec/3600),m=Math.floor(sec%3600/60),s=Math.floor(sec%60),cs=Math.floor((sec%1)*100);
  return `${h}:${String(m).padStart(2,"0")}:${String(s).padStart(2,"0")}.${String(cs).padStart(2,"0")}`;
}
function assEscape(s) {
  return String(s).replace(/\\/g,"\\\\").replace(/\{/g,"\\{").replace(/\}/g,"\\}").replace(/\r?\n/g," ");
}
function makeAss(plan) {
  const header=`[Script Info]
ScriptType: v4.00+
PlayResX: 720
PlayResY: 1280
ScaledBorderAndShadow: yes
[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,DejaVu Sans,46,&H00FFFFFF,&H0000FFFF,&H00101010,&H80000000,-1,0,1,3,1,2,50,50,110,1
[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
`;
  let offset=0, events=[];
  for(const seg of plan.segments){
    for(const c of (plan.captions||[])){
      const a=Math.max(c.start,seg.start),b=Math.min(c.end,seg.end);
      if(b<=a) continue;
      events.push(`Dialogue: 0,${assTime(offset+a-seg.start)},${assTime(offset+b-seg.start)},Default,,0,0,0,,${assEscape(c.text)}`);
    }
    offset+=seg.end-seg.start;
  }
  return header+events.join("\n")+"\n";
}
async function probeHasAudio(file) {
  try {
    const {stdout}=await execFileAsync("ffprobe",["-v","error","-select_streams","a:0","-show_entries","stream=codec_type","-of","csv=p=0",file]);
    return stdout.trim().length>0;
  } catch { return false; }
}
app.post("/api/render", requireUser, upload.single("video"), async (req,res)=>{
  const input=req.file?.path, work=path.join(os.tmpdir(),"cc-"+randomUUID());
  let output=path.join(work,"clipcraft-short.mp4");
  try {
    if(!req.file) return res.status(400).json({error:"Video file is required."});
    await fs.mkdir(work,{recursive:true});
    const plan=validatePlan(JSON.parse(req.body.plan||"{}"),Number(req.body.duration));
    if(!plan.segments?.length) return res.status(400).json({error:"A valid edit plan is required."});
    const hasAudio=await probeHasAudio(input);
    const filter=[],videoLabels=[],audioLabels=[];
    plan.segments.forEach((s,i)=>{
      filter.push(`[0:v]trim=start=${s.start}:end=${s.end},setpts=PTS-STARTPTS,scale=720:1280:force_original_aspect_ratio=increase,crop=720:1280,fps=30,setsar=1[v${i}]`);
      videoLabels.push(`[v${i}]`);
      if(hasAudio){
        filter.push(`[0:a]atrim=start=${s.start}:end=${s.end},asetpts=PTS-STARTPTS,aresample=44100[a${i}]`);
        audioLabels.push(`[a${i}]`);
      }
    });
    if(hasAudio) filter.push(`${videoLabels.map((v,i)=>v+audioLabels[i]).join("")}concat=n=${plan.segments.length}:v=1:a=1[vout][aout]`);
    else filter.push(`${videoLabels.join("")}concat=n=${plan.segments.length}:v=1:a=0[vout]`);
    const filterPath=path.join(work,"filters.txt");
    await fs.writeFile(filterPath,filter.join(";\n"));
    const assPath=path.join(work,"captions.ass");
    await fs.writeFile(assPath,makeAss(plan));
    const args=["-y","-i",input,"-filter_complex_script",filterPath,"-map","[vout]"];
    if(hasAudio) args.push("-map","[aout]");
    args.push("-vf",`subtitles=${assPath.replace(/:/g,"\\:")}`,"-c:v","libx264","-preset","veryfast","-crf","23","-pix_fmt","yuv420p");
    if(hasAudio) args.push("-c:a","aac","-b:a","128k");
    args.push("-movflags","+faststart","-t",String(OUTPUT_MAX),output);
    await execFileAsync("ffmpeg",args,{timeout:240000,maxBuffer:10*1024*1024});
    const stat=await fs.stat(output);
    if(!stat.size) throw new Error("FFmpeg produced an empty video.");
    res.setHeader("Content-Type","video/mp4");
    res.setHeader("Content-Disposition",'attachment; filename="clipcraft-short.mp4"');
    res.setHeader("Content-Length",stat.size);
    const stream=createReadStream(output);
    stream.on("error",()=>res.destroy());
    stream.on("close",()=>{fs.rm(work,{recursive:true,force:true}).catch(()=>{});});
    stream.pipe(res);
  } catch(e) {
    console.error("Render failed:",e);
    res.status(500).json({error:e.message||"Video rendering failed."});
    await fs.rm(work,{recursive:true,force:true}).catch(()=>{});
  } finally {
    if(input) await fs.rm(input,{force:true}).catch(()=>{});
  }
});

app.use((err,_req,res,_next)=>{
  if(err instanceof multer.MulterError && err.code==="LIMIT_FILE_SIZE") return res.status(413).json({error:"Maximum upload size is 500 MB."});
  res.status(400).json({error:err.message||"Request error."});
});

app.listen(PORT,"0.0.0.0",()=>console.log(`ClipCraft API listening on ${PORT}`));
