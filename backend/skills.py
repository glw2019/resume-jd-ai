# backend/skills.py
import re
from typing import Dict, List
import spacy

nlp = spacy.load("en_core_web_sm")

# Loose token fallback is skipped for these (common English / high false-positive rate).
_SINGLE_TOKEN_FALLBACK_BLOCKLIST = frozenset({
    "go", "his", "as", "is", "or", "an", "am", "be", "do", "if", "in", "it", "no", "of", "on", "so", "to", "up", "we",
    "me", "my", "he", "at", "by", "us",
})


TECHNICAL = [
    # IT/互联网
    "python", "java", "c++", "c#", "javascript", "typescript",
    "sql", "nosql", "postgresql", "mysql", "machine learning", "deep learning", "nlp", "computer vision",
    "large language models", "generative ai", "pandas", "numpy", "scikit-learn", "pytorch", "tensorflow", "fastapi",
    "flask", "django", "golang", "go programming", "ruby", "rust", "php",
    "react", "angular", "vue", "next.js", "nuxt.js", "node.js",
    "express", "spring boot", "rest apis", "graphql", "websockets", "terraform",
    "elasticsearch", "firebase", "nginx", "microservices", "devops", "ci/cd", "api development", "cloud computing",
    "data engineering", "etl",

    # 金融
    "r programming", "r language", "vba", "financial modeling", "risk analysis",
    "portfolio management", "derivatives", "quantitative analysis", "time series analysis", "forecasting",
    "reuters eikon", "tradingview", "fixed income", "equity research",
    "credit analysis", "valuation", "algo trading", "backtesting", "asset allocation", "hedge funds",

    # 医疗健康
    "clinical research", "epidemiology", "biostatistics", "genetics", "bioinformatics", "data visualization",
    "health data analysis", "electronic health records", "ehr", "hl7", "fhir", "pacs",
    "hospital information systems", "lab techniques", "clinical trials", "imaging analysis", "patient monitoring",
    "medical coding", "icd-10", "hipaa compliance", "patient care", "telemedicine", "nursing care",
    "pharmacology", "medical imaging", "public health",

    # 教育培训
    "curriculum design", "lesson planning", "pedagogy", "elearning tools", "instructional design", "lms",
    "educational data mining", "assessment analytics", "learning analytics", "classroom management", "student assessment", "online teaching",
    "curriculum development", "academic advising",

    # 设计/创意
    "graphic design", "visual communication", "typography", "color theory", "branding", "adobe photoshop",
    "adobe illustrator", "adobe indesign", "coreldraw", "PS", "AE", "AI", "PR", "C4D",
    "motion graphics", "animation", "video editing", "after effects",
    "premiere pro", "ux/ui design", "blender", "cinema 4d", "3ds max", "maya",

    # 酒店/旅游
    "front office operations", "reservation systems", "property management", "housekeeping management", "travel planning", "tour coordination",
    "event management", "destination knowledge", "revenue management", "crm systems", "booking analytics", "guest relations",
    "concierge services", "hospitality operations", "banquet operations", "yield management", "guest experience",

    # 咨询/法律
    "business analysis", "strategic planning", "market research", "swot analysis", "contract drafting", "regulatory compliance",
    "intellectual property", "case study analysis", "legal research", "litigation support", "due diligence", "management consulting",
    "feasibility studies", "policy analysis", "regulatory advisory", "compliance consulting",

    # 市场/公关/广告
    "digital marketing", "seo/sem", "content marketing", "social media management", "marketing analytics",
    "campaign management", "brand strategy", "market segmentation", "copywriting", "influencer marketing", "email marketing",
    "media planning", "performance marketing",

    # 销售/客服/运营
    "crm", "lead generation", "sales forecasting", "account management", "customer retention", "customer support",
    "complaint handling", "ticketing systems", "pipeline management", "cold calling", "upselling", "cross-selling",
    "sla management", "omnichannel support", "churn reduction", "sales operations", "customer success",

    # 人力/行政/法务
    "recruitment", "talent acquisition", "onboarding", "employee engagement", "hr policies", "office administration",
    "scheduling", "event planning", "policy implementation", "legal compliance", "contract management", "regulatory knowledge",
    "documentation", "performance management", "compensation benchmarking", "payroll processing", "visa processing", "employee relations",
    "labor law", "organizational design",

    # 生产制造/物流
    "manufacturing operations", "quality control", "process optimization", "lean manufacturing", "inventory management", "supply chain management",
    "procurement", "transportation coordination", "erp systems", "warehouse management systems", "autocad", "production planning",
    "capacity planning", "six sigma", "root cause analysis", "statistical process control", "bill of materials", "production scheduling",

    # 餐饮/生活服务
    "food preparation", "menu planning", "hygiene and safety", "order management", "event coordination", "pos systems",
    "inventory tracking", "sales analysis", "kitchen operations", "food costing", "banquet service", "food safety management",
    "hospitality service",

    # 零售/服务业
    "point of sale", "pos", "customer relationship management", "visual merchandising", "product placement", "retail analytics",
    "sales reports", "stock analysis", "inventory turnover", "shrinkage control", "category management", "merchandise planning",
    "store operations", "loss prevention",

    # 项目管理
    "project planning", "risk management", "resource allocation", "budget management", "agile", "scrum",
    "kanban", "waterfall", "pmi/pmbok", "milestone tracking", "sprint planning", "stakeholder reporting",
    "change control", "status reporting", "dependency management",

    # 高级管理
    "business strategy", "corporate governance", "financial planning", "m&a", "kpi analysis", "organizational development",
    "change management", "executive decision making", "dashboarding", "board reporting", "investor relations", "p&l ownership",
    "strategic partnerships", "operating model design",

    # 电子 / 电气 / 通信
    "analog circuit design", "digital circuit design", "circuit design", "power electronics", "electrical systems", "electronic systems",
    "embedded systems", "embedded software", "firmware development", "microcontroller programming", "hardware debugging", "hardware validation",
    "pcb design", "schematic design", "circuit simulation", "signal processing", "digital signal processing", "control systems",
    "sensor integration", "rf engineering", "antenna design", "wireless communication", "telecommunication systems", "network protocols",
    "5g technology", "4g lte", "fiber optic communication", "satellite communication", "modulation techniques", "network optimization",
    "base station deployment", "iot systems", "edge computing", "fpga development", "asic design", "vlsi design",
    "embedded linux", "real-time operating systems", "rtos", "power systems", "smart grid", "battery management systems",
    "electric vehicle systems", "motor control", "high voltage systems", "low voltage systems", "energy management systems", "emi emc testing",
    "electronic testing", "failure analysis", "reliability engineering", "industrial automation", "plc programming",

    # 产品
    "product management", "product strategy", "product planning", "product roadmap", "product lifecycle management", "user research",
    "user interviews", "requirements analysis", "requirements gathering", "competitive analysis", "market analysis", "feature prioritization",
    "product requirement document", "prd", "user stories", "use cases", "wireframing", "prototyping",
    "a/b testing", "growth strategy", "conversion optimization", "product analytics", "go-to-market strategy", "stakeholder alignment",

    # 财务 / 审计 / 税务
    "accounting", "financial accounting", "management accounting", "cost accounting", "accounts payable", "accounts receivable",
    "general ledger", "financial reporting", "financial statements", "month-end closing", "budgeting", "variance analysis",
    "cash flow management", "tax compliance", "tax reporting", "corporate tax", "indirect tax", "gst",
    "vat", "audit planning", "internal audit", "external audit", "audit testing", "audit documentation",
    "financial controls", "internal controls", "sox compliance", "ifrs", "gaap", "payroll accounting",
    "reconciliation", "bank reconciliation",

    # 直播 / 影视 / 传媒
    "video production", "film production", "broadcast production", "live streaming", "live broadcast", "content production",
    "content planning", "script writing", "storyboarding", "camera operation", "lighting design", "sound recording",
    "audio editing", "color grading", "post-production", "media operations", "broadcast operations", "short-form video production",
    "social media content", "content strategy", "audience engagement", "livestream hosting", "studio operations", "visual storytelling",

    # 物流 / 仓储 / 司机
    "logistics management", "warehouse operations", "warehouse management", "inventory control", "stock control", "order fulfillment",
    "shipping coordination", "receiving operations", "picking and packing", "route planning", "delivery operations", "fleet management",
    "transportation management", "last-mile delivery", "dispatching", "customs declaration", "import export operations", "freight forwarding",
    "cold chain logistics", "supply chain operations", "cargo handling", "safety compliance", "dangerous goods handling",
    "forklift operation", "pallet jack operation",

    # 采购 / 贸易
    "strategic sourcing", "supplier management", "vendor management", "supplier negotiation", "purchase orders", "contract negotiation",
    "cost reduction", "supplier evaluation", "supplier development", "rfq", "rfi", "tender management",
    "international trade", "trade compliance", "customs clearance", "incoterms", "shipping documentation", "letter of credit",
    "demand planning", "material planning",

    # 汽车
    "automotive engineering", "vehicle diagnostics", "vehicle maintenance", "automotive repair", "electric vehicles", "ev systems",
    "battery testing", "high voltage safety", "powertrain systems", "chassis systems", "braking systems", "adas",
    "vehicle calibration", "automotive electronics", "can bus", "lin bus", "obd", "telematics",
    "diagnostic troubleshooting", "quality inspection", "automotive manufacturing", "vehicle testing", "after-sales service",

    # 房地产 / 建筑
    "real estate sales", "real estate valuation", "leasing", "tenant management", "facility management", "construction management",
    "site management", "quantity surveying", "cost estimation", "tendering", "contract administration", "building inspection",
    "structural design", "civil engineering", "architectural design", "interior design", "bim modeling", "mep coordination",
    "construction safety", "project scheduling", "defect management", "green building",

    # 能源 / 环保 / 农业
    "renewable energy", "solar energy", "wind energy", "energy management", "energy efficiency", "carbon accounting",
    "carbon footprint analysis", "esg reporting", "sustainability reporting", "environmental impact assessment", "environmental monitoring", "waste management",
    "water treatment", "air quality monitoring", "pollution control", "environmental compliance", "agriculture operations", "crop management",
    "soil analysis", "irrigation management", "pest control", "food safety", "farm management", "organic farming",
    "greenhouse management"
]

TOOLS = [
    # IT/互联网
    "git", "github", "gitlab", "jira", "postman", "slack",
    "teams", "vscode", "pycharm", "intellij", "sublime", "eclipse",
    "selenium", "cypress", "jmeter", "prometheus", "grafana", "docker",
    "kubernetes", "jenkins", "ansible", "aws", "azure", "gcp", "datadog",
    "splunk", "redis", "mongodb", "kafka", "webpack", "github actions", "gitlab ci",

    # 金融
    "excel", "tableau", "power bi", "google sheets", "metatrader", "interactive brokers",
    "bloomberg terminal", "refinitiv eikon", "factset", "capital iq", "pitchbook", "bloomberg api",
    "matlab", "sas",

    # 医疗健康
    "tidyverse", "ggplot2", "matplotlib", "sas", "epic", "cerner",
    "meditech", "philips intellispace", "ibm watson health", "confluence", "trello", "hl7 tools",
    "epic hyperspace", "cerner powerchart", "meditech expanse", "dicom viewers",

    # 教育培训
    "moodle", "blackboard", "canvas", "kahoot", "edmodo", "nearpod",
    "quizlet", "padlet", "mentimeter", "google classroom", "microsoft teams", "zoom",
    "articulate storyline", "camtasia", "turnitin",

    # 设计/创意
    "adobe creative suite", "figma", "sketch", "canva", "invision", "miro",
    "notion", "zeplin", "audition", "blender", "photoshop", "illustrator", "indesign",

    # 酒店/旅游
    "opera pms", "fidelio", "amadeus", "sabre", "booking.com platform", "expedia partner tools",
    "google maps", "asana", "opera cloud", "oracle hospitality", "siteminder", "travelport",
    "tripadvisor management",

    # 咨询/法律
    "lexisnexis", "westlaw", "legal databases", "document management systems", "spss", "clio",
    "relativity", "everlaw", "kira systems", "stata", "nvivo",

    # 市场/公关/广告
    "google ads", "meta ads manager", "linkedin campaign manager", "hubspot", "salesforce marketing cloud",
    "google analytics", "semrush", "ahrefs", "moz", "hootsuite",
    "sprout social", "mailchimp", "marketo", "google tag manager",

    # 销售/客服/运营
    "salesforce", "zoho crm", "microsoft dynamics", "pipedrive", "zendesk", "freshdesk",
    "intercom", "livechat", "gong", "outreach", "salesloft", "freshsales",
    "servicenow", "jira service management",

    # 人力/行政/法务
    "sap successfactors", "workday", "bamboohr", "oracle hcm", "hris systems", "microsoft office",
    "word", "google workspace", "adp", "paycom", "gusto", "docusign",
    "ironclad",

    # 生产制造/物流
    "sap", "oracle netsuite", "mes", "manufacturing execution system", "wms", "tms",
    "autocad", "powerpoint", "solidworks", "catia", "ansys", "minitab",
    "rockwell factorytalk",

    # 餐饮/生活服务
    "toast", "square", "open table", "resy", "whatsapp for business",
    "micros pos", "oracle simphony", "sevenrooms", "opentable",

    # 零售/服务业
    "shopify", "magento", "lightspeed", "square pos", "shopify pos", "lightspeed retail",
    "oracle retail", "salesforce commerce cloud",

    # 项目管理
    "microsoft project", "monday.com", "jira software", "azure devops", "smartsheet", "clickup",
    "microsoft planner",

    # 高级管理
    "oracle financials", "kpi tracking systems", "corporate dashboards", "strategic planning tools", "salesforce crm analytics", "anaplan",
    "adaptive insights", "looker",

    # 电子 / 电气 / 通信
    "altium designer", "cadence", "orcad", "kicad", "eagle pcb", "pads",
    "ltspice", "pspice", "multisim", "proteus", "keil", "iar embedded workbench",
    "stm32cubeide", "vivado", "quartus", "xilinx", "matlab", "simulink",
    "labview", "verilog", "vhdl", "uart", "spi", "i2c",
    "can bus", "modbus", "mqtt", "tcp/ip", "wireshark", "gns3",
    "cisco packet tracer", "ns3", "oscilloscope", "logic analyzer", "spectrum analyzer", "signal generator",
    "multimeter", "network analyzer", "plc", "siemens tia portal", "rockwell studio 5000", "autocad electrical",
    "etap", "pscad", "aws iot", "azure iot hub",

    # 产品
    "axure", "balsamiq", "google analytics", "mixpanel", "amplitude", "hotjar",
    "firebase analytics",

    # 财务 / 审计 / 税务
    "quickbooks", "xero", "sage", "freshbooks", "netsuite", "workday financial management",
    "hyperion", "blackline", "acl analytics", "caseware", "tax software", "myob",
    "tally", "kingdee", "yonyou",

    # 直播 / 影视 / 传媒
    "adobe premiere pro", "premiere pro", "after effects", "adobe audition", "davinci resolve", "final cut pro",
    "avid media composer", "obs studio", "streamlabs", "vmix", "tricaster", "cinema 4d",
    "maya", "capcut", "youtube studio", "tiktok creator tools",

    # 物流 / 仓储 / 司机
    "erp", "warehouse scanners", "barcode scanner", "rf scanner", "gps tracking system", "fleet management system",
    "route optimization software",

    # 采购 / 贸易
    "ariba", "coupa", "procurement system", "supplier portal", "e-sourcing platform", "trade documentation system",
    "customs declaration system",

    # 汽车
    "obd scanner", "diagnostic scanner", "canalyzer", "canoe", "siemens nx", "vector tools",
    "adas calibration tools", "battery tester", "workshop management system", "crm",

    # 房地产 / 建筑
    "revit", "bim", "navisworks", "sketchup", "archicad", "rhino",
    "lumion", "enscape", "ms project", "primavera p6", "bluebeam", "costx",
    "planswift", "procore", "buildertrend", "property management system",

    # 能源 / 环保 / 农业
    "gis", "arcgis", "qgis", "energyplus", "homer pro", "pv syst",
    "pvsyst", "helioscope", "scada", "environmental monitoring equipment", "water quality meter", "air quality monitor",
    "soil testing kit", "farm management software", "drone mapping"
]

SOFT = [
    # IT/互联网
    "communication", "teamwork", "leadership", "problem solving", "adaptability", "time management",
    "collaboration", "presentation", "critical thinking", "analytical thinking", "creativity", "attention to detail",
    "negotiation",

    # 金融
    "decision making", "financial literacy", "market awareness", "regulatory knowledge", "compliance awareness", "multitasking",
    "risk judgment", "attention to numbers", "ethical judgment",

    # 医疗健康
    "empathy", "patient interaction", "compassion", "bedside manner", "clinical judgment",

    # 教育培训
    "public speaking", "mentorship", "patience", "conflict resolution", "instructional clarity", "learner empathy",

    # 设计/创意
    "visual storytelling", "client interaction", "project planning",

    # 酒店/旅游
    "customer service", "organizational skills", "hospitality mindset", "cultural sensitivity", "guest focus",

    # 咨询/法律
    "strategic thinking", "confidentiality", "logical reasoning", "structured communication",

    # 市场/公关/广告
    "brand sensitivity", "trend awareness", "persuasive writing",

    # 销售/客服/运营
    "persuasion", "target orientation", "organization", "resilience", "active listening", "objection handling",

    # 人力/行政/法务
    "stakeholder management", "planning", "discretion", "fairness", "policy interpretation",

    # 生产制造/物流
    "cross-functional communication", "process discipline", "operational rigor",

    # 餐饮/生活服务
    "training", "stress management", "service warmth", "hygiene discipline",

    # 零售/服务业
    "customer focus", "sales drive",

    # 项目管理
    "risk assessment", "accountability", "conflict management", "prioritization",

    # 高级管理
    "vision", "stakeholder engagement", "team management", "executive presence", "strategic judgment", "decisiveness",

    # 电子 / 电气 / 通信
    "troubleshooting", "systems thinking", "technical documentation", "quality awareness", "safety awareness", "precision",
    "cross-functional collaboration", "root cause thinking", "continuous improvement",

    # 产品
    "user empathy", "business sense", "stakeholder communication", "structured thinking", "ownership", "customer orientation",
    "data-driven decision making",

    # 财务 / 审计 / 税务
    "accuracy", "integrity", "compliance mindset", "numerical reasoning", "risk awareness", "deadline management",
    "professional skepticism",

    # 直播 / 影视 / 传媒
    "storytelling", "audience awareness", "pressure handling", "on-site coordination", "aesthetic judgment", "content sensitivity",
    "fast execution",

    # 物流 / 仓储 / 司机
    "punctuality", "route awareness", "reliability", "physical stamina", "coordination", "emergency handling",
    "service attitude",

    # 采购 / 贸易
    "commercial awareness", "cost consciousness", "relationship management", "vendor communication", "detail orientation", "follow-up discipline",

    # 汽车
    "diagnostic thinking", "hands-on ability", "customer communication", "service mindset", "technical curiosity",

    # 房地产 / 建筑
    "site coordination", "cost awareness", "stakeholder coordination", "contract awareness", "schedule awareness",

    # 能源 / 环保 / 农业
    "sustainability mindset", "environmental awareness", "fieldwork adaptability", "data accuracy", "long-term thinking", "community communication"
]

CREDENTIALS = [
    # IT / 互联网 / AI
    "computer science degree", "software engineering degree", "information technology degree", "AWS Certified Cloud Practitioner", "AWS Certified Solutions Architect", "Microsoft Azure Fundamentals",
    "Azure Administrator Associate", "Google Cloud Professional Cloud Architect", "Google Cloud certification", "CompTIA A+", "CompTIA Network+", "CompTIA Security+",
    "Cisco CCNA", "Cisco CCNP", "CISSP", "CISM", "CEH", "Oracle Certified Professional",
    "Oracle Certified Professional Java SE", "Certified Kubernetes Administrator", "CKA", "CKAD", "Certified ScrumMaster", "CSM",
    "PMP", "CAPM",

    # 电子 / 电气 / 通信
    "electrical engineering degree", "electronics engineering degree", "telecommunications engineering degree", "communications engineering degree", "PE license", "Professional Engineer license",
    "registered engineer", "chartered engineer", "CEng", "FCC license", "radio operator license", "IPC certification",
    "IPC-A-610", "IPC/WHMA-A-620", "electrical safety certification", "low voltage electrician license", "high voltage electrician license", "PLC certification",

    # 产品
    "Certified Product Manager", "AIPMM certification", "CSPO", "Certified Scrum Product Owner", "CBAP", "CCBA",
    "Google UX Design Certificate", "Google Data Analytics Professional Certificate", "IBM Data Analyst Professional Certificate",

    # 客服 / 运营
    "CCXP", "Certified Customer Experience Professional", "ICMI Contact Center Certification", "Zendesk Support Administrator certification", "Salesforce Certified Administrator", "Salesforce certification",
    "Six Sigma Yellow Belt", "Six Sigma Green Belt", "Lean Six Sigma certification",

    # 销售
    "CPSP", "Certified Professional Sales Person", "HubSpot Sales Software certification", "insurance license", "real estate salesperson license", "securities license",
    "financial adviser representative license", "Series 7", "SIE",

    # 人力 / 行政 / 法务
    "human resources degree", "SHRM-CP", "SHRM-SCP", "PHR", "SPHR", "CIPD",
    "Certified Payroll Professional", "HRIS certification", "employment law certificate", "law degree", "LLB", "JD degree",
    "bar admission", "qualified lawyer", "practicing certificate", "legal practice certificate", "paralegal certificate", "notary public",
    "Certified Regulatory Compliance Manager",

    # 财务 / 审计 / 税务
    "accounting degree", "finance degree", "CPA", "Certified Public Accountant", "ACCA", "CIMA",
    "CMA", "CIA", "CISA", "chartered accountant", "tax agent license", "Enrolled Agent",
    "CFE", "DipIFR", "ACCA Diploma in IFRS", "AIPB Certified Bookkeeper", "QuickBooks ProAdvisor certification",

    # 金融
    "economics degree", "banking and finance degree", "CFA", "Chartered Financial Analyst", "FRM", "Financial Risk Manager",
    "CFP", "Certified Financial Planner", "CAIA", "CIIA", "CISI certification", "fund management license",
    "financial adviser license", "ACAMS", "Certified Anti-Money Laundering Specialist", "Bloomberg Market Concepts",

    # 医疗 / 健康
    "medical degree", "MBBS", "MD", "nursing diploma", "Bachelor of Nursing", "Master of Nursing",
    "registered nurse", "RN license", "nursing license", "nursing board registration", "medical license", "physician license",
    "pharmacy license", "pharmacist registration", "physiotherapy license", "radiographer license", "Good Clinical Practice", "BLS certification",
    "Basic Life Support", "ACLS certification", "Advanced Cardiovascular Life Support", "CPR certification", "First Aid certification", "phlebotomy certification",
    "medical coding certification", "ICD-10 certification", "infection control certification",

    # 教育培训
    "education degree", "teaching degree", "teacher certification", "teaching license", "qualified teacher status", "QTS",
    "TESOL", "TEFL", "CELTA", "DELTA", "early childhood education certificate", "Montessori certification",
    "special education certification", "instructional design certificate", "curriculum design certificate", "school counseling certification", "training and assessment certification", "adult education certification",

    # 设计 / 创意
    "design degree", "graphic design degree", "industrial design degree", "Adobe Certified Professional", "AutoCAD certification", "Autodesk certification",
    "NCIDQ", "architecture degree",

    # 直播 / 影视 / 传媒
    "media production degree", "film production degree", "broadcasting degree", "journalism degree", "Adobe Certified Professional Premiere Pro", "Adobe Certified Professional After Effects",
    "Avid certification", "DaVinci Resolve certification", "FAA Part 107 remote pilot certificate", "drone pilot license",

    # 市场 / 公关 / 广告
    "marketing degree", "communications degree", "public relations degree", "Google Ads certification", "Google Analytics certification", "Meta Blueprint certification",
    "HubSpot Content Marketing certification", "HubSpot Inbound Marketing certification", "HubSpot SEO certification", "CIM certification", "chartered marketer", "Accredited in Public Relations",
    "APR certification",

    # 酒店 / 旅游
    "hospitality management degree", "tourism management degree", "hotel management diploma", "food hygiene certificate", "food safety certificate", "HACCP certification",
    "tour guide license", "travel agent license", "IATA certification", "Amadeus certification", "Sabre certification",

    # 餐饮 / 生活服务
    "ServSafe certification", "chef certification", "culinary diploma", "barista certification", "bartending license", "cosmetology license",
    "beautician license", "massage therapist license", "childcare certification", "eldercare certification",

    # 零售 / 服务业
    "retail management certificate", "cash handling certification", "loss prevention certification", "visual merchandising certificate",

    # 生产制造
    "manufacturing engineering degree", "mechanical engineering degree", "industrial engineering degree", "Six Sigma Black Belt", "Lean Bronze Certification",     "ISO 9001 Lead Auditor",
    "ISO 14001 Lead Auditor", "CNC certification", "welding certification", "forklift license", "OSHA 30-Hour certification",
    "NEBOSH", "SolidWorks certification",

    # 物流 / 仓储 / 司机
    "APICS CPIM", "APICS CSCP", "CLTD", "reach truck license", "commercial driver license", "CDL",
    "driving license", "dangerous goods certification", "hazmat certification", "Licensed Customs Broker",

    # 采购 / 贸易
    "CIPS", "CPSM", "FITT certification", "Certified Professional Contract Manager", "CPCM", "Certified International Trade Professional",
    "CITP",

    # 汽车
    "automotive engineering degree", "ASE certification", "ASE L3 Advanced Technology Certification", "vehicle repair license", "EV technician certification", "battery safety certification",
    "high voltage safety certification", "diagnostic technician certification",

    # 房地产 / 建筑
    "real estate license", "property agent license", "broker license", "civil engineering degree", "construction management degree", "quantity surveying degree",
    "RICS", "MRICS", "construction safety certification", "workplace safety certification", "BIM certification", "Revit certification",
    "registered architect", "LEED AP", "LEED Green Associate",

    # 项目管理
    "Project Management Professional", "Certified Associate in Project Management", "PMI-ACP", "Agile Certified Practitioner", "PRINCE2 Foundation", "PRINCE2 Practitioner",
    "Professional Scrum Master", "PSM", "SAFe Agilist", "SAFe certification", "PgMP", "PfMP",
    "PMI-RMP",

    # 咨询 / 翻译 / 法律
    "MBA", "ATA certification", "court interpreter certification", "NAATI certification", "IELTS", "TOEFL",
    "HSK", "JLPT", "TOPIK",

    # 能源 / 环保 / 农业
    "environmental science degree", "environmental engineering degree", "agriculture degree", "NABCEP certification", "solar PV certification", "wind energy certification",
    "Certified Energy Manager", "GRESB certification", "GRI certification", "ISO 14064 certification", "environmental impact assessment certification", "pesticide applicator license",
    "organic farming certification",

    # 高级管理
    "EMBA", "Certified Corporate Director", "ICD.D", "Lean Six Sigma Black Belt"
]

def _normalize_text(text: str) -> str:
    # lowercase and keep alphanumerics and common symbols
    return re.sub(r"[^a-z0-9\+\#\-\s]", " ", text.lower())


def _find_terms(text: str, terms: List[str]) -> List[str]:
    t = _normalize_text(text)
    found = []
    for term in terms:
        # normalize term for matching
        term_norm = re.sub(r"[^a-z0-9\+\#\-\s]", " ", term.lower()).strip()
        if not term_norm:
            continue
        # use word-boundary-like matching by surrounding spaces
        if (" " + term_norm + " ") in (" " + t + " "):
            found.append(term)
        else:
            # fallback: check phrase tokens present (skip risky single-token English words)
            tokens = term_norm.split()
            if len(tokens) == 1:
                tok = tokens[0]
                if len(tok) <= 1 or tok in _SINGLE_TOKEN_FALLBACK_BLOCKLIST:
                    continue
            if all(tok in t.split() for tok in tokens):
                found.append(term)
    return sorted(set(found))


# def extract_skills_categorized(text: str) -> Dict[str, List[str]]:
#     """
#     Returns dict: {"technical": [...], "tools":[...], "soft":[...], "other_phrases":[...]}
#     """
#     technical = _find_terms(text, TECHNICAL)
#     tools = _find_terms(text, TOOLS)
#     soft = _find_terms(text, SOFT)

#     # try to extract other candidate phrases (noun-chunks) for additional skills
#     doc = nlp(text)
#     phrases = set()
#     for nc in doc.noun_chunks:
#         candidate = nc.text.strip().lower()
#         # keep short useful phrases
#         if 2 <= len(candidate.split()) <= 4 and len(candidate) < 40:
#             phrases.add(candidate)

#     # remove ones already recognized
#     others = [p for p in sorted(phrases) if p not in technical and p not in tools and p not in soft]

#     return {
#         "technical": technical,
#         "tools": tools,
#         "soft_skills": soft,
#         "other_phrases": others[:40]  # limit returned count
#     }


def extract_nlp_vocabulary_tags(text: str) -> Dict[str, List[str]]:
    """NLP vocabulary match (TECHNICAL / TOOLS / SOFT / CREDENTIALS) for LLM boost."""
    return {
        "technical": _find_terms(text, TECHNICAL),
        "tools": _find_terms(text, TOOLS),
        "soft_skills": _find_terms(text, SOFT),
        "credentials": _find_terms(text, CREDENTIALS),
    }


def extract_skills_categorized(text: str):
    """
    返回结构化技能，包括 Primary / Secondary。
    Primary: TECHNICAL + TOOLS + SOFT + CREDENTIALS
    Secondary: NLP 抽取短名词短语 + LLM 二级拓展
    """
    technical = _find_terms(text, TECHNICAL)
    tools = _find_terms(text, TOOLS)
    soft = _find_terms(text, SOFT)
    credentials = _find_terms(text, CREDENTIALS)

    doc = nlp(text)
    phrases = set()
    for nc in doc.noun_chunks:
        candidate = nc.text.strip().lower()
        if 2 <= len(candidate.split()) <= 4 and len(candidate) < 40:
            phrases.add(candidate)

    others = [
        p for p in sorted(phrases)
        if p not in technical and p not in tools and p not in soft and p not in credentials
    ]

    primary, secondary = merge_skill_lists(technical + tools + soft + credentials, others)

    return {
        "primary": primary,
        "secondary": secondary,
        "technical": technical,
        "tools": tools,
        "soft_skills": soft,
        "credentials": credentials,
    }

def rank_missing_skills(resume_text: str, jd_text: str):
    """
    Returns a list of dicts: [{"skill": "Docker", "count_in_jd": 3}, ...]
    Ordered by frequency in JD (desc).
    """
    resume = extract_skills_categorized(resume_text)
    jd = extract_skills_categorized(jd_text)

    # resume_set = set(resume["technical"] + resume["tools"] + resume["soft_skills"])
    # jd_set = set(jd["technical"] + jd["tools"] + jd["soft_skills"])
    resume_set = set(resume.get("primary", []))
    jd_set = set(jd.get("primary", []))

    missing = jd_set - resume_set

    counts = []
    text_norm = _normalize_text(jd_text)
    for m in missing:
        m_norm = re.sub(r"[^a-z0-9\+\#\-\s]", " ", m.lower()).strip()
        # count occurrences (simple)
        cnt = len(re.findall(r"\b" + re.escape(m_norm) + r"\b", text_norm))
        counts.append({"skill": m, "count_in_jd": cnt})

    # sort by frequency desc then alphabetically
    counts_sorted = sorted(counts, key=lambda x: (-x["count_in_jd"], x["skill"]))
    return counts_sorted

def normalize_skill_name(skill: str) -> str:
    """
    作用：
    - 统一大小写、去掉特殊字符
    - 保证主技能与二级技能比对时一致
    """
    return re.sub(r"[^a-z0-9\+\#\- ]", "", skill.lower()).strip()

def merge_skill_lists(primary: list, secondary: list):
    """
    去重 Primary/Secondary，保证 Primary 优先
    """
    seen = set()
    primary_norm = []
    for s in primary:
        s_norm = normalize_skill_name(s)
        if s_norm not in seen:
            seen.add(s_norm)
            primary_norm.append(s)
    secondary_norm = []
    for s in secondary:
        s_norm = normalize_skill_name(s)
        if s_norm not in seen:
            seen.add(s_norm)
            secondary_norm.append(s)
    return primary_norm, secondary_norm
