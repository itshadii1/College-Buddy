#!/usr/bin/env bash
set -e
BASE=http://localhost:8000

# logins
STU=$(curl -sX POST $BASE/login -H "Content-Type: application/json" -d '{"username":"alice","role":"student"}' | jq -r .access_token)
PRO=$(curl -sX POST $BASE/login -H "Content-Type: application/json" -d '{"username":"bob","role":"professor"}' | jq -r .access_token)
ADM=$(curl -sX POST $BASE/login -H "Content-Type: application/json" -d '{"username":"carol","role":"administrator"}' | jq -r .access_token)

# student ✅
curl -sX POST $BASE/ask -H "Authorization: Bearer $STU" -H "Content-Type: application/json" \
  -d '{"question":"What is the student attendance policy?"}' | jq .topic,.role

# student 🚫 (expect 403)
curl -s -o /dev/null -w "%{http_code}\n" -X POST $BASE/ask -H "Authorization: Bearer $STU" \
  -H "Content-Type: application/json" -d '{"question":"Explain seed grant rules for faculty"}'

# professor ✅
curl -sX POST $BASE/ask -H "Authorization: Bearer $PRO" -H "Content-Type: application/json" \
  -d '{"question":"How do seed grants work for faculty research?"}' | jq .topic,.role

# professor 🚫 (expect 403)
curl -s -o /dev/null -w "%{http_code}\n" -X POST $BASE/ask -H "Authorization: Bearer $PRO" \
  -H "Content-Type: application/json" -d '{"question":"Share the university recruitment policy"}'

# admin ✅
curl -sX POST $BASE/ask -H "Authorization: Bearer $ADM" -H "Content-Type: application/json" \
  -d '{"question":"What is the Recruitment Policy about?"}' | jq .topic,.role
