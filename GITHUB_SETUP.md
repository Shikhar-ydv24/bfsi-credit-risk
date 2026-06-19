# GitHub Setup Guide

Step-by-step instructions to push this project to GitHub and deploy on Streamlit Cloud.

---

## PART 1 — Create a Private GitHub Repository

### Step 1: Create account / log in
Go to [github.com](https://github.com) and sign in.

### Step 2: Create new repository

1. Click the **"+"** button (top-right) → **"New repository"**
2. Fill in:
   - **Repository name:** `bfsi-credit-risk`
   - **Description:** `BFSI Credit Risk Intelligence Platform — XGBoost + Streamlit`
   - **Visibility:** ✅ **Private** (required per project NDA)
   - **Do NOT** initialise with README (we'll push our own)
3. Click **"Create repository"**

---

## PART 2 — Push Code from Your Computer

### Step 3: Install Git (if not already)

**Windows:** Download from [git-scm.com](https://git-scm.com/download/win)  
**macOS:** `brew install git` or it comes with Xcode Command Line Tools  
**Linux:** `sudo apt install git` or `sudo yum install git`

Verify:
```bash
git --version
```

### Step 4: Configure Git identity (first time only)

```bash
git config --global user.name "Your Name"
git config --global user.email "your@email.com"
```

### Step 5: Navigate to project folder

```bash
cd path/to/bfsi_credit_risk

# Example on Windows:
# cd C:\Users\YourName\Documents\bfsi_credit_risk

# Example on macOS/Linux:
# cd ~/Documents/bfsi_credit_risk
```

### Step 6: Initialise Git and push

```bash
# Initialise local git repo
git init

# Stage all files
git add .

# First commit
git commit -m "Initial commit: BFSI Credit Risk Platform"

# Rename branch to main
git branch -M main

# Link to your GitHub remote
# Replace YOUR_USERNAME with your actual GitHub username
git remote add origin https://github.com/YOUR_USERNAME/bfsi-credit-risk.git

# Push to GitHub
git push -u origin main
```

You'll be prompted for your GitHub **username** and **password** (use a Personal Access Token as password — see Step 7).

### Step 7: Create a Personal Access Token (PAT)

GitHub no longer accepts plain passwords for push. Use a PAT instead:

1. Go to **GitHub → Settings → Developer settings → Personal access tokens → Tokens (classic)**
2. Click **"Generate new token (classic)"**
3. Name: `bfsi-project-token`
4. Expiration: 90 days
5. Scopes: ✅ `repo` (full repo access)
6. Click **"Generate token"** — **copy it immediately** (shown only once)
7. Use this token as the password when `git push` prompts you

---

## PART 3 — Branch Protection (Best Practice)

### Step 8: Protect the main branch

1. Go to your repo on GitHub → **Settings → Branches**
2. Click **"Add branch protection rule"**
3. Branch name pattern: `main`
4. Enable:
   - ✅ Require a pull request before merging
   - ✅ Require status checks to pass before merging (if using CI)
   - ✅ Do not allow bypassing the above settings
5. Click **"Create"**

### Step 9: Disable forking

1. Go to **Settings → General**
2. Scroll to **"Features"**
3. Uncheck **"Allow forking"**
4. Save

### Step 10: Disable public wikis and discussions

In **Settings → General → Features:**
- Uncheck **Wikis** (or ensure visibility is private)
- Uncheck **Discussions** if not needed

---

## PART 4 — Deploy on Streamlit Cloud

### Step 11: Connect Streamlit Cloud

1. Go to **[share.streamlit.io](https://share.streamlit.io)**
2. Click **"Sign in with GitHub"** — authorise Streamlit
3. Click **"New app"**

### Step 12: Configure deployment

Fill in:
- **Repository:** `YOUR_USERNAME/bfsi-credit-risk`
- **Branch:** `main`
- **Main file path:** `app.py`
- **App URL** (optional): custom slug like `bfsi-credit-risk`

Click **"Deploy!"**

### Step 13: Wait for build

Streamlit Cloud will:
1. Clone your repo
2. Install `requirements.txt`
3. Launch the app

Takes 2–5 minutes. Watch the build logs.

Your app will be live at:
```
https://YOUR_USERNAME-bfsi-credit-risk-app-XXXX.streamlit.app
```

---

## PART 5 — Day-to-Day Git Workflow

### Making changes and pushing updates

```bash
# After editing files locally:

# Check what changed
git status

# Stage changes
git add .
# Or stage specific files:
git add pages/dashboard.py

# Commit with a descriptive message
git commit -m "Add vintage analysis to portfolio analytics page"

# Push to GitHub
git push

# Streamlit Cloud auto-redeploys on every push to main ✅
```

### Pulling changes (if collaborating)

```bash
git pull origin main
```

### Check commit history

```bash
git log --oneline
```

---

## PART 6 — Add Collaborators (if required)

1. Go to repo → **Settings → Collaborators and teams**
2. Click **"Add people"**
3. Enter GitHub username or email
4. Set role: **Write** or **Admin**
5. They'll receive an email invitation

---

## PART 7 — Transfer Repository Ownership

When you're ready to submit/transfer:

1. Go to repo → **Settings → General**
2. Scroll down to **"Danger Zone"**
3. Click **"Transfer"**
4. Enter the target username (e.g., `ZethetaIntern` or whoever)
5. Type the repo name to confirm
6. Click **"I understand, transfer this repository"**

⚠️ **You will lose access** once transferred. Make a local backup first:
```bash
# Make a zip backup before transferring
cd ..
zip -r bfsi_credit_risk_backup.zip bfsi_credit_risk/
```

---

## Troubleshooting

### "remote: Repository not found"
- Check the repo URL: `git remote -v`
- Make sure you're using your correct GitHub username
- Re-set remote: `git remote set-url origin https://github.com/CORRECT_USERNAME/bfsi-credit-risk.git`

### "Authentication failed"
- Use a Personal Access Token (PAT) as password, not your GitHub password
- Or set up SSH keys: [docs.github.com/en/authentication](https://docs.github.com/en/authentication)

### Streamlit app crashes with MemoryError
- The free tier has 1 GB RAM
- Reduce dataset size in `data_gen.py`: change `n=2000` to `n=500`
- Add `@st.cache_data` to all data-loading functions (already done)

### "ModuleNotFoundError" on Streamlit Cloud
- Make sure all packages are in `requirements.txt`
- Check package names are spelled correctly (e.g., `scikit-learn` not `sklearn`)

---

## File Checklist Before Pushing

```
✅ app.py
✅ requirements.txt
✅ .gitignore
✅ README.md
✅ Dockerfile
✅ .streamlit/config.toml
✅ pages/__init__.py
✅ pages/dashboard.py
✅ pages/eda.py
✅ pages/ml_model.py
✅ pages/risk_seg.py
✅ pages/screener.py
✅ pages/batch_scoring.py
✅ pages/portfolio_analytics.py
✅ pages/stress_test.py
✅ pages/regulatory.py
✅ pages/about.py
✅ utils/__init__.py
✅ utils/data_gen.py
✅ utils/model_utils.py
✅ utils/shap_utils.py
✅ data/.gitkeep
✅ models/.gitkeep
```
