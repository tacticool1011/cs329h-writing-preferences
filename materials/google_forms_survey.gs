/** @OnlyCurrentDoc */

function buildSurvey() {
  const form = FormApp.getActiveForm();
  if (!form || form.getId() !== '1wC31GIt8Tm5lXBzN330PCYsOy2jcbBm25Z3mnnYowjg') {
    throw new Error('Open Apps Script from the CS 329H Survey form.');
  }
  if (form.isPublished()) {
    throw new Error('Build this survey while the form is unpublished.');
  }
  const items = form.getItems();
  if (items.length !== 1 || items[0].getType() !== FormApp.ItemType.MULTIPLE_CHOICE ||
      items[0].getTitle() !== 'Untitled Question') {
    throw new Error('Expected a blank form with one default multiple-choice question.');
  }
  const data = surveyContent();
  form.setTitle('Email Writing and Draft Choices')
    .setDescription(
      'This voluntary Stanford CS 329H class study explores how people write and choose email drafts. ' +
      'You’ll write three emails for fictional situations and then choose which draft you would send ' +
      'in 36 comparisons. Responses will be kept separate from recruitment contact details. ' +
      'Please leave out real names, email addresses, and other identifying details. ' +
      'You may stop at any time before submitting by closing the form.'
    )
    .setCollectEmail(false)
    .setLimitOneResponsePerUser(false)
    .setPublishingSummary(false)
    .setShuffleQuestions(false)
    .setProgressBar(true)
    .setShowLinkToRespondAgain(false)
    .setConfirmationMessage('Thank you for taking part in the CS 329H email writing study.');
  items[0].asMultipleChoiceItem()
    .setTitle('Do you agree to participate in this class study?')
    .setChoiceValues(['I agree to participate.'])
    .setRequired(true);
  form.addPageBreakItem().setTitle('Write three emails')
    .setHelpText('Write each email as you normally would, without AI assistance. Use fictional names or placeholders.');
  for (const [i, prompt] of data.prompts.entries()) {
    form.addParagraphTextItem()
      .setTitle('Email ' + (i + 1) + ' of 3. ' + prompt)
      .setRequired(true);
  }
  for (const [position, situation, first, second] of data.choices) {
    if ((position - 1) % 6 === 0) {
      const page = Math.ceil(position / 6);
      const section = form.addPageBreakItem().setTitle('Draft choices ' + page + ' of 6');
      if (page === 1) {
        section.setHelpText('Imagine you are the sender in each situation. Read both drafts, then pick the one you would send. There are no right or wrong answers.');
      }
    }
    form.addMultipleChoiceItem()
      .setTitle('Choice ' + position + ' of 36. Which draft would you send?')
      .setHelpText(situation + '\n\nDRAFT 1\n' + first + '\n\nDRAFT 2\n' + second)
      .setChoiceValues(['Draft 1', 'Draft 2'])
      .setRequired(true);
  }
  const questions = form.getItems(FormApp.ItemType.MULTIPLE_CHOICE);
  if (questions.length !== 37 || form.getItems(FormApp.ItemType.PARAGRAPH_TEXT).length !== 3 ||
      form.getItems(FormApp.ItemType.PAGE_BREAK).length !== 7 || form.collectsEmail() ||
      form.hasLimitOneResponsePerUser() || form.isPublished()) {
    throw new Error('Unexpected form structure or settings. Review before publishing.');
  }
  for (const [i, [position, situation, first, second]] of data.choices.entries()) {
    const question = questions[i + 1].asMultipleChoiceItem();
    if (!question.isRequired() ||
        question.getHelpText() !== situation + '\n\nDRAFT 1\n' + first + '\n\nDRAFT 2\n' + second ||
        question.getChoices().map(choice => choice.getValue()).join('/') !== 'Draft 1/Draft 2') {
      throw new Error('Check Choice ' + position + ' before publishing.');
    }
  }
  console.log('Verified 3 writing prompts and 36 draft choices. The form is unpublished.');
}

function surveyContent() {
  return {
  "prompts": [
    "You finished a draft of a term paper and want the Professor's feedback on it before the deadline. Write the email.",
    "A meeting with your manager, John, is scheduled for Thursday at 2pm, but a conflict came up. Write an email asking to move it.",
    "Your friend Kevin invited you to their birthday dinner on Saturday, but you cannot go. Write an email declining."
  ],
  "choices": [
    [
      1,
      "Thanking a friend's parents for hosting you over a holiday weekend",
      "Hi Mr. and Mrs. Patel,\n\nThank you for hosting me at your house over Thanksgiving. I stayed for three nights. The dinner and the hike were both good.\n\nI've sent a small gift by mail. It went out by regular mail, so it may take several days to arrive. If it hasn't arrived by the end of next week, let me know and I'll check with the post office. It's addressed to both of you at the house.\n\nIf I left anything behind in the guest room, let me know and I can arrange to pick it up the next time I'm in town.\n\nJordan",
      "hi mr and mrs patel!!\n\njust wanted to say a huge thank you for having me over thanksgiving. three nights with you guys was honestly the best part of my break. the dinner was incredible, I'm still thinking about it, and the hike was so much fun even if I was dying on that last hill lol.\n\nyou made me feel so at home and I really can't thank you enough. I sent a little gift in the mail as a small thank you, it should show up soon!\n\nhope I get to see you both again soon. give anika a hug from me :)\n\njordan"
    ],
    [
      2,
      "Handing off a task to a coworker before vacation",
      "sam -\n\nI'm out all of next week so the weekly sales report is on you this time. it's due wednesday, same as always.\n\neverything you need is in the shared folder. the template is there and so is the data. open the template, drop in the new numbers from the data file, update the dates at the top, and check that the totals line up with last week's format before you send it. if a number looks way off compared to the previous weeks, double check the data before you send it, don't just guess.\n\nit goes out wednesday, so don't leave it until wednesday morning. start it monday or tuesday so there's time to fix things if something's broken.\n\nI won't be checking email while I'm out. if there's an actual emergency, text me. otherwise just use your best judgment and handle it.\n\nonce it's done, send it out the same way I normally do, to the usual list, and keep a copy in the shared folder so there's a record of it.\n\nthat should be everything you need.\n\njordan",
      "sam - heads up, I'm out all of next week. you'll need to do the weekly sales report, it's due wednesday. template and data are both in the shared folder, same place as usual. text me only if there's an actual emergency.\n\njordan"
    ],
    [
      3,
      "Thanking a friend's parents for hosting you over a holiday weekend",
      "Dear Mr. and Mrs. Patel,\n\nI hope this note finds you both well. I wanted to write to express my heartfelt gratitude for your generous hospitality over the Thanksgiving weekend. Staying with you for those three nights was truly one of the highlights of my year, and I cannot thank you enough for welcoming me so warmly into your home.\n\nThe Thanksgiving dinner was absolutely wonderful. It was a meal I will remember for a long time, and I so enjoyed sharing it with your family. The hike was equally memorable; it was a joy to spend the afternoon outdoors together.\n\nAs a small token of my appreciation, I have sent a gift by mail, which I hope will arrive shortly. It is a modest gesture compared to everything you did for me, but I wanted you to know how much your kindness meant to me.\n\nThank you again for making me feel like part of the family. I very much hope to see you both again soon.\n\nWith warmest regards and gratitude,\nJordan Lee",
      "hi mr and mrs patel,\n\njust wanted to send a quick note to say thanks for having me over thanksgiving. I stayed the three nights and it was a really nice break from school. the dinner was great, way more food than I'm used to, and the hike was a good way to work some of it off.\n\nit was nice to get out of the dorm for a few days and be somewhere that actually felt like a home for the holiday. I know having an extra person around for three nights is extra work, especially with all the cooking for thanksgiving, so I appreciate it. honestly the whole weekend was a good reset before the end of the quarter, which I needed.\n\nI sent a small gift in the mail as a thank you. it went out a couple days ago so it should get to you sometime this week or next.\n\nanyway, thanks again for everything. hope the rest of your holiday season goes well and that things calm down a bit now that thanksgiving is over :)\n\njordan"
    ],
    [
      4,
      "Asking a TA for a two day extension on a problem set",
      "Hi Maya,\n\nI'm writing about Problem Set 4, which is due this Friday. I've been sick with the flu since Tuesday, and it has made it hard to get much done this week. I've been trying to rest as much as possible so I can get back on track quickly. Between the fever and feeling worn out, I haven't been able to sit down and work through the problems the way I normally would, and I don't think I can finish them properly by Friday.\n\nI'd like to ask whether I could have an extension until Sunday. Two extra days would give me time to recover a bit and then work through the problem set carefully, rather than rushing through it while I'm still sick. I think the result would be much better work than anything I could turn in on Friday.\n\nIf it would help, I can send you a note from the health center confirming that I've been sick. Just let me know if you need it, or if there's anything else I should do to make the request official.\n\nThanks for considering this.\n\nBest,\nJordan",
      "Dear Maya,\n\nI hope you are doing well. I have been ill with the flu since Tuesday, and I would be very grateful for an extension on Problem Set 4, due Friday, until Sunday. I can provide a note from the health center. Thank you so much for your kindness and understanding.\n\nWarm regards,\nJordan Lee"
    ],
    [
      5,
      "Asking a TA for a two day extension on a problem set",
      "Hi Maya,\n\nI've had the flu since Tuesday and haven't been able to finish Problem Set 4, which is due Friday. I'm requesting an extension until Sunday. I can send a health center note if needed. Let me know if that works.\n\nJordan",
      "Hi Maya,\n\nI hope you're doing well! I've had the flu since Tuesday, so I've fallen behind on Problem Set 4, which is due Friday. Would it be possible to have until Sunday? I can send a health center note if that helps. I really appreciate you taking the time to consider this, thank you!\n\nBest,\nJordan"
    ],
    [
      6,
      "Asking a TA for a two day extension on a problem set",
      "Dear Maya,\n\nI hope this message finds you well. I am writing regarding Problem Set 4, which is due this Friday. Since Tuesday, I have been ill with the flu, and as a result I have been unable to devote the necessary time and attention to the assignment. I do not believe I would be able to complete it to a satisfactory standard by the original deadline. I have been following the recommended rest and treatment in the hope of recovering as quickly as possible, but I remain unable to work effectively at present.\n\nI would therefore like to respectfully request an extension until Sunday. The additional two days would allow me to recover sufficiently and then complete the problem set with the care it requires, rather than submitting incomplete or rushed work.\n\nShould documentation be required, I would be glad to provide a note from the health center confirming my illness. Please let me know if any further information or a formal request through another channel would be necessary.\n\nThank you very much for your time and consideration.\n\nSincerely,\nJordan Lee",
      "hey Maya!\n\nhope your week's been going better than mine lol :) so I've had the flu since tuesday and it's honestly knocked me out, I haven't been able to sit down and do pset 4 at all. I know it's due friday and I hate asking, but I wanted to reach out instead of just turning in something half done. I'd rather be upfront about it now than wait until the last minute and make things more complicated for you.\n\nwould it be at all possible to get until sunday? those two extra days would really help me get better first and then actually work through the problems properly instead of rushing them while I'm still sick. totally understand if not, I know you've got a ton of people to deal with.\n\nalso happy to grab a note from the health center if you need one, just let me know and I'll send it over.\n\nseriously, thank you for being so helpful this quarter, office hours have been a lifesaver. really appreciate you even considering this! hope you get some rest this weekend too :)\n\nJordan"
    ],
    [
      7,
      "Thanking a friend's parents for hosting you over a holiday weekend",
      "hi mr and mrs patel,\n\nthanks for having me for the three nights over thanksgiving! the dinner and the hike were both great. I sent a little gift in the mail as a thank you, should show up soon :) hope the rest of your holidays are good.\n\njordan",
      "Hi Mr. and Mrs. Patel,\n\nThank you for hosting me for three nights over Thanksgiving. I really enjoyed the dinner and the hike. I've sent a small gift by mail as a thank you, and it should arrive soon. I hope you have a good rest of the holiday season.\n\nBest,\nJordan"
    ],
    [
      8,
      "Following up with a recruiter after an interview",
      "Dear Ms. Whitfield,\n\nI hope you are having a wonderful week. Thank you again for taking the time to interview me last Monday for the data analyst role. I truly enjoyed our conversation and learning more about the team, and it left me even more excited about the opportunity.\n\nI have not yet heard back regarding next steps, and I wanted to follow up to say that I remain very interested in the position. Would you be able to share the expected timeline for a decision? I would be very grateful for any update you are able to provide.\n\nThank you so much for your time and kindness throughout this process.\n\nWarmest regards,\nJordan Lee",
      "Dear Ms. Whitfield,\n\nI am writing to follow up on my application. I interviewed for the data analyst position last Monday and have not yet received a response. I remain very interested in the role. Please advise on the expected timeline for a decision.\n\nRegards,\nJordan Lee"
    ],
    [
      9,
      "Following up with a recruiter after an interview",
      "Hi Dana,\n\nI hope you're doing well. I'm following up on my interview last Monday for the data analyst role. I haven't heard back yet about next steps, so I wanted to check in and let you know that I'm still very interested in the position.\n\nCould you share what the timeline for a decision looks like? I understand these processes can take some time, but it would help to know roughly when I can expect to hear back, so I can plan around it.\n\nThanks for your time, and I look forward to hearing from you.\n\nBest,\nJordan",
      "Hi Dana,\n\nI hope you're having a great week! I really enjoyed meeting you during my interview last Monday for the data analyst role, and I've been thinking about our conversation ever since. It made me even more excited about the team and the work you're doing.\n\nI haven't heard back yet, so I wanted to follow up and let you know I'm still very interested in the position. Could you share what the timeline for a decision looks like?\n\nThanks so much for all your help throughout the process. I really appreciate it!\n\nBest,\nJordan"
    ],
    [
      10,
      "Handing off a task to a coworker before vacation",
      "Hi Sam,\n\nI'm out next week, so you'll be handling the weekly sales report. It's due Wednesday.\n\nThe template and the data are both in the shared folder. Open the template, add the new numbers from the data file, and update the dates at the top. Keep the same column order and chart layout as the template, and don't rearrange anything, since people compare it week to week. Before sending it, check that the totals match the format of last week's report. If any number looks very different from previous weeks, check it against the data instead of guessing. If the data file is missing a day, note that at the bottom of the report rather than filling it in.\n\nSince it's due Wednesday, start it by Tuesday at the latest so there's time to fix any problems. When you're done, save the finished file in the shared folder next to the template, with the date in the file name.\n\nI won't be checking email while I'm out. If there's an emergency, you can reach me by text. For anything else, use your judgment.\n\nJordan",
      "hey sam!!\n\nso sorry to dump this on you but I'm out next week. could you take the weekly sales report? it's due wednesday. template + data are in the shared folder. text me if anything goes wrong. you're the best, seriously owe you one!! :D\n\njordan"
    ],
    [
      11,
      "Following up with a recruiter after an interview",
      "hi Dana,\n\nhope things are good :) just following up on my interview last monday for the data analyst role. haven't heard anything back yet so figured I'd check in. I'm still really interested in the position for sure.\n\nany idea what the timeline looks like for a decision? no rush at all, just trying to get a sense of when I might hear something so I can plan around it. I know these things take time with a bunch of candidates and everyone's schedules, so totally get it if it's still in progress.\n\nthanks!\nJordan",
      "Dear Ms. Whitfield,\n\nI hope this message finds you well. I am writing to follow up on my interview last Monday for the data analyst position. I have not yet received an update regarding the next steps in the process, and I wanted to confirm that I remain very interested in the role.\n\nWould you be able to share the expected timeline for a decision? Any information you are able to provide would be appreciated, as it would help me plan accordingly.\n\nThank you for your time, and I look forward to hearing from you.\n\nBest regards,\nJordan Lee"
    ],
    [
      12,
      "Handing off a task to a coworker before vacation",
      "Dear Sam,\n\nI will be out of the office next week. During my absence, you will be responsible for the weekly sales report, which is due on Wednesday.\n\nThe report template and the required data are located in the shared folder. Please complete the report using the template and verify the totals before submission. Please begin the report early enough to resolve any issues before the deadline.\n\nI will not be monitoring email during this period. In the event of an emergency, I can be reached by text message. All other matters should be handled at your discretion.\n\nRegards,\nJordan Lee",
      "Dear Sam,\n\nI will be out of the office for the entirety of next week. During my absence, you will be responsible for preparing the weekly sales report, which is due on Wednesday.\n\nThe report template and the required data are located in the shared folder. Please use the template as provided and populate it with the current week's figures from the data file. The dates in the header must be updated, and the totals should be verified against the format of the previous week's report before submission. Any figures that differ substantially from prior weeks should be checked against the source data rather than estimated.\n\nGiven the Wednesday deadline, I recommend beginning the report no later than Tuesday in order to allow time to resolve any issues that arise. Once the report has been finalized, please distribute it to the usual recipients and retain a copy in the shared folder.\n\nI will not be monitoring email during this period. In the event of an emergency, I can be reached by text message. All other matters should be handled at your discretion.\n\nRegards,\nJordan Lee"
    ],
    [
      13,
      "Declining a client's extra request outside the agreed scope",
      "Hi Laura,\n\nThe additional dashboard isn't included in our current contract, so we can't add it to the existing work. We can provide a separate quote for the dashboard if you want one. The current work is still on schedule and is not affected.\n\nJordan",
      "Dear Ms. Alvarez,\n\nI hope this message finds you well. Thank you very much for your request regarding an additional dashboard. I am truly grateful for your confidence in our work, and it has been a genuine pleasure collaborating with you and your team on this project.\n\nAfter reviewing the request carefully, I regret to inform you that the dashboard falls outside the scope of our current contract, and we are therefore unable to include it as part of the existing engagement. I sincerely apologize for any inconvenience this may cause.\n\nWe would, however, be delighted to assist with this work. We would be happy to prepare a separate quote for the dashboard at your convenience, and I would be glad to discuss your requirements in further detail.\n\nPlease also allow me to assure you that all current work remains fully on schedule and will not be affected in any way.\n\nThank you once again for your kind request and continued trust. I very much look forward to hearing from you.\n\nWith warm regards,\nJordan Lee"
    ],
    [
      14,
      "Asking a professor for a recommendation letter",
      "hi professor chen!!\n\nhope you're doing well :) I took your statistical learning class last spring (got an A!!) and honestly it was my favorite class I've ever taken. it's a big part of why I'm applying to a summer research program now, which I'm super excited about.\n\nwould you be up for writing me a rec letter?? it would mean so much to me. the deadline's march 1, and I can send over my cv and statement whenever is good for you.\n\ntotally understand if you're swamped, and thank you so much either way, you're the best!! :D\n\njordan",
      "Hi Professor Chen,\n\nI took your Statistical Learning course last spring and received an A. I'm applying to a summer research program and need a recommendation letter. I'm asking whether you can write one.\n\nThe application deadline is March 1. Letters are submitted directly through the program's online portal, and the portal will email you a link once I list you as a recommender. The letter should address my performance in your course and my preparation for research.\n\nIf you agree, I'll send my CV and my personal statement. The CV lists my coursework, grades and prior work, and the statement describes the research I want to do over the summer and why I'm applying. You can use either one when writing the letter.\n\nPlease let me know whether you can write it. If you agree, I'll add you as a recommender on the portal right away, and the link will be sent to your university email address.\n\nIf you need any other information from me, tell me what it is and I'll send it the same day.\n\nJordan"
    ],
    [
      15,
      "Telling group project teammates the project is behind",
      "Hi everyone,\n\nI hope your week is going okay. I wanted to check in about our presentation, which is now one week away. Right now our slides are about half done, so we're a bit behind where we should be.\n\nCould everyone finish their section by Sunday? That way we'll have time to put everything together and make sure it flows well. I'd also like to suggest a call on Monday to go through the full deck and figure out anything that's still missing.\n\nLet me know if Monday works for you. Thanks, everyone!\n\nJordan",
      "Dear team,\n\nI hope you are all well. Our presentation is one week away, and the slides are about half complete. Would you kindly finish your sections by Sunday? I would also love to hold a call on Monday. Thank you all so much for your wonderful work!\n\nWarm regards,\nJordan Lee"
    ],
    [
      16,
      "Declining a client's extra request outside the agreed scope",
      "Hi Laura,\n\nThanks for your message about the additional dashboard. I looked into it, and unfortunately it isn't included in the scope of our current contract, so we aren't able to add it as part of the existing work.\n\nWe'd be happy to put together a separate quote for the dashboard, though. If you'd like to go ahead with that, just let me know and I'll send one over. If it helps, I can also walk you through what would be involved.\n\nIn the meantime, the current work is still on schedule, and this won't affect our timeline.\n\nThanks,\nJordan",
      "Hi Laura,\n\nThank you so much for reaching out about the additional dashboard! I really appreciate you thinking of us, and it's great to hear that you're finding the work we've done so far valuable enough to want more of it. Working with your team has been a real highlight for us.\n\nI did look into it carefully, and unfortunately the dashboard isn't part of the scope covered by our current contract, so we aren't able to add it as part of the existing work. I'm sorry I can't give you a simpler answer there.\n\nThat said, we'd genuinely love to help with it. We'd be very happy to put together a separate quote for the dashboard, and I can get that to you quickly if you'd like to move forward.\n\nI also want to reassure you that everything we're currently working on is still right on schedule, and this won't affect our timeline at all.\n\nThanks again for your trust in us and for such a great partnership so far. I really look forward to hearing your thoughts!\n\nBest,\nJordan"
    ],
    [
      17,
      "Telling group project teammates the project is behind",
      "Dear team,\n\nOur presentation is scheduled for one week from today. The slides are currently approximately half complete, which leaves a significant amount of work remaining.\n\nEach member must finish their assigned section by Sunday. Please add your completed section directly to the shared slide deck so that the presentation can be reviewed as a whole. Sections should follow the agreed format.\n\nI propose a call on Monday to review the full presentation and resolve any remaining issues before we rehearse. Please confirm whether you are available on Monday and indicate a time that works for you.\n\nRegards,\nJordan Lee",
      "Dear team,\n\nI hope you are all doing well, and I want to begin by saying how much I have enjoyed working with each of you on this project. Our presentation is now one week away, and at the moment our slides are about half complete.\n\nWould it be possible for everyone to finish their section by Sunday? I know how busy this time of the quarter is, and I truly appreciate all the effort you have already put in. I would also love to schedule a call on Monday so that we can review everything together.\n\nThank you all so much. I am confident we will finish strong together.\n\nWarm regards,\nJordan Lee"
    ],
    [
      18,
      "Asking a landlord to fix a broken heater",
      "Dear Mr. Russo,\n\nI am writing to notify you that the heater in my apartment has not been working since Sunday. I have reviewed the thermostat settings and attempted to restart the unit, but neither has restored heat. The problem appears to be with the heater itself. The issue has persisted for several days.\n\nThe apartment has consequently become cold, most noticeably during the evenings and overnight.\n\nI am requesting that a repair visit be arranged within this week. My availability is limited to weekday evenings. Please schedule the visit accordingly and notify me of the confirmed date and arrival window in advance, so that I can be present to provide access.\n\nShould the technician require any details regarding the unit, its model, or the circumstances of the failure prior to the visit, please inform me and I will supply them promptly. Please also advise whether any preparation of the space around the unit is required before the technician arrives.\n\nI would appreciate written confirmation once the appointment has been scheduled, including the name of the technician.\n\nRegards,\nJordan Lee",
      "mr russo -\n\nheater in my apartment stopped working sunday. hasn't come back on. apartment's cold, especially at night.\n\nneed someone to come fix it this week. it's been like this for days now so it needs to happen this week, not next. I'm only around weekday evenings, so it has to be an evening. let me know which day and what time they're coming. if they need anything from me before the visit, tell me ahead of time.\n\nalready tried the thermostat and restarting it, didn't help, so it's the heater itself.\n\nconfirm when it's scheduled and who's coming.\n\njordan"
    ],
    [
      19,
      "Asking a professor for a recommendation letter",
      "Hi Professor Chen,\n\nI hope you're doing well. I took your Statistical Learning course last spring and received an A. I'm applying to a summer research program, and I'm writing to ask whether you would be willing to write a recommendation letter for me.\n\nYour course was the one that got me interested in research in the first place. The way it connected the theory to real data sets made me want to keep working on problems like the ones we saw in class, and this program would give me the chance to do that over the summer. Since you saw my work closely during the course, I think you'd be able to speak to it well.\n\nThe application deadline is March 1. If you're willing, I'll send you my CV and my personal statement so you have the full picture of what I'm applying for and what I've done so far. I'm also happy to answer any questions or meet during office hours if that would be helpful.\n\nThanks for considering this.\n\nBest,\nJordan",
      "Hi Professor Chen,\n\nI took your Statistical Learning course last spring and received an A. I'm applying to a summer research program, and I was wondering if you'd be willing to write me a recommendation letter. The deadline is March 1, and I can send my CV and statement. Thanks for considering it.\n\nBest,\nJordan"
    ],
    [
      20,
      "Declining a client's extra request outside the agreed scope",
      "laura -\n\nre: the extra dashboard. it's not in the contract, so we're not doing it as part of the current work. the contract covers what we scoped at the start and a new dashboard is a separate project, with its own design, data connections and testing. it can't just be folded in.\n\nif you want it, we can quote it separately. send over what it needs to show, which data it pulls from and who's using it, and we'll price it from there. without that info the quote won't be accurate. the quote will cover design, build and testing as its own line item, separate from the current invoice.\n\nto be clear, nothing on the dashboard gets started until there's a signed quote. any work on it before then would be outside what you're paying for.\n\ncurrent work is on schedule. this request doesn't change that and we're not shifting any of the existing timeline to fit it in.\n\nif you want the quote, let me know. if not, we'll keep going with what's in the contract.\n\njordan",
      "Hi Laura,\n\nThank you so much for your message! I'm really glad to hear you're interested in an additional dashboard, and it means a lot that you'd think of us for it. We've genuinely enjoyed working with you and your team, and it's been one of my favorite projects this year.\n\nI took a careful look, and unfortunately the dashboard isn't covered by our current contract, so we can't add it to the existing work. I know that's not the answer you were hoping for, and I'm sorry about that.\n\nThe good news is that we'd love to help with it as a separate piece of work. I'd be very happy to put together a quote for you, and if it's helpful, we could set up a quick call so I make sure the quote reflects exactly what you need.\n\nI also want to reassure you that everything we're currently working on is still on schedule, so nothing changes there.\n\nThanks again for reaching out and for being such a great partner. I really appreciate it!\n\nBest,\nJordan"
    ],
    [
      21,
      "Asking a landlord to fix a broken heater",
      "Dear Mr. Russo,\n\nI am writing to report that the heater in my apartment stopped working on Sunday. It has not functioned since that time. I have checked the thermostat settings and attempted to restart the unit, without success. The fault therefore appears to be in the heater itself. I have not attempted any further repairs, in order to avoid causing additional damage to the unit.\n\nAs a result, the apartment is cold, particularly in the evenings and early mornings. The cold has been noticeable throughout the day as well.\n\nI request that a repair visit be scheduled this week. I am available on weekday evenings. Please arrange the visit for one of those evenings and inform me in advance of the date and expected time of arrival so that I can ensure access to the apartment.\n\nIf the repair technician requires any information about the unit or the nature of the fault before the visit, please let me know and I will provide it.\n\nPlease confirm the scheduled date in writing at your earliest opportunity.\n\nRegards,\nJordan Lee",
      "Dear Mr. Russo,\n\nI hope you and your family are doing well, and I hope you had a lovely weekend. I want to begin by thanking you for always being such a thoughtful and responsive landlord; it has made living here a real pleasure.\n\nI am writing because the heater in my apartment unfortunately stopped working on Sunday. Despite my efforts, I have not been able to get it running again, and the apartment has become quite cold, particularly in the evenings and early mornings.\n\nI would be very grateful if it were possible to arrange for a repair visit sometime this week. I am available on weekday evenings and would be happy to accommodate whatever time is most convenient for you or the repair technician. I know how busy this time of year can be, so I appreciate you making time for this.\n\nThank you so much for your help with this. I truly appreciate everything you do, and please do not hesitate to let me know if there is anything you need from me.\n\nWith warm regards,\nJordan Lee"
    ],
    [
      22,
      "Telling group project teammates the project is behind",
      "Hi everyone,\n\nJust a heads up that our presentation is in a week and the slides are only about half done. Could everyone finish their section by Sunday? I'd also suggest a quick call on Monday to go over everything. Thanks, everyone!\n\nJordan",
      "Dear team,\n\nOur presentation is scheduled for one week from today. At present, the slides are approximately half complete, and we are behind schedule.\n\nEach member is required to complete their assigned section of the slides by Sunday. Sections should be added directly to the shared slide deck in the agreed format. Incomplete sections will need to be addressed before we can rehearse.\n\nI propose that we hold a call on Monday to review the full presentation and assign any remaining tasks. Please confirm your availability for Monday and indicate a time that works for you.\n\nRegards,\nJordan Lee"
    ],
    [
      23,
      "Apologizing to the team for an error in a shared report",
      "hi team,\n\nquick heads up, tuesday's report had the numbers from the wrong quarter in it. sorry about that! I've attached the corrected version, so please use that one and ignore the old one. if you already forwarded the old one to anyone, could you send them the new version too?\n\nto stop it from happening again, I added a check that makes sure the data matches the right quarter before a report goes out. so we should be good going forward :)\n\nthanks for bearing with me, and let me know if anything still looks off!\n\njordan",
      "Dear team,\n\nI am writing to inform you of an error in the report circulated on Tuesday. The report included figures from the wrong quarter. I apologize for any confusion this may have caused.\n\nA corrected version of the report is attached. Please disregard the original version and refer to the attached file going forward.\n\nTo prevent this from recurring, I have added a check to the reporting process that confirms the data corresponds to the correct quarter before any report is distributed.\n\nThank you for your understanding. Please let me know if you have any questions.\n\nBest regards,\nJordan Lee"
    ],
    [
      24,
      "Declining a client's extra request outside the agreed scope",
      "Dear Ms. Alvarez,\n\nI hope this message finds you well. Thank you very much for your request regarding an additional dashboard. I am truly grateful for your confidence in our work, and it has been a genuine pleasure collaborating with you and your team on this project.\n\nAfter reviewing the request carefully, I regret to inform you that the dashboard falls outside the scope of our current contract, and we are therefore unable to include it as part of the existing engagement. I sincerely apologize for any inconvenience this may cause.\n\nWe would, however, be delighted to assist with this work. We would be happy to prepare a separate quote for the dashboard at your convenience, and I would be glad to discuss your requirements in further detail.\n\nPlease also allow me to assure you that all current work remains fully on schedule and will not be affected in any way.\n\nThank you once again for your kind request and continued trust. I very much look forward to hearing from you.\n\nWith warm regards,\nJordan Lee",
      "Hi Laura,\n\nThe additional dashboard isn't included in our current contract, so we can't add it to the existing work. We can provide a separate quote for the dashboard if you want one. The current work is still on schedule and is not affected.\n\nJordan"
    ],
    [
      25,
      "Telling group project teammates the project is behind",
      "Dear team,\n\nOur presentation is in one week, and the slides are approximately half complete. Each member must finish their section by Sunday. I propose a call on Monday to review the presentation. Please confirm your availability.\n\nRegards,\nJordan Lee",
      "hey all - presentation's in a week and slides are only like half done, so we're behind. everyone finish your section by sunday, put it straight in the shared deck. call monday to go over everything. lmk what time works.\n\njordan"
    ],
    [
      26,
      "Declining a client's extra request outside the agreed scope",
      "hi laura,\n\nthanks for sending over the request for the extra dashboard, appreciate you thinking of us for it. I took a look, and unfortunately it's not something that's covered in the contract we have right now. the contract covers the work we scoped out at the start, and a new dashboard would be a pretty separate piece of work on top of that, with its own design, data hookups and testing. I know this probably isn't the answer you were hoping for, but I wanted to be upfront about it.\n\nthat said, we'd be happy to put together a separate quote for it :) if you want to go that route, just let me know and I can get something over to you. it'd help to know roughly what you want the dashboard to show and who's going to be using it, so the quote is actually accurate.\n\nin the meantime, everything we're already working on is still on schedule, so this won't slow any of that down either way.\n\nlet me know what you think, and thanks again!\n\njordan",
      "hi laura,\n\nthanks for the note! the extra dashboard isn't part of our current contract, so we can't add it as is, but happy to send a separate quote for it :) everything we're already working on is still on schedule.\n\njordan"
    ],
    [
      27,
      "Asking a landlord to fix a broken heater",
      "Dear Mr. Russo,\n\nI hope this message finds you well. I am writing to let you know that the heater in my apartment stopped working on Sunday. I have tried adjusting the thermostat and restarting the unit, but unfortunately I have not been able to get it working again.\n\nAs a result, the apartment has become rather cold, especially in the evenings and overnight. I wanted to bring this to your attention as soon as possible before the weather becomes any colder.\n\nWould it be possible to arrange a repair visit sometime this week? I am available on weekday evenings, and I would be happy to work around whatever time is most convenient for you or the technician. Please let me know the date and approximate time once the visit is scheduled, and I will make sure to be at home.\n\nIf there is any information about the heater that would be helpful before the visit, please do not hesitate to ask.\n\nThank you very much for your help with this, and I look forward to hearing from you.\n\nBest regards,\nJordan Lee",
      "hi mr russo, the heater in my apartment stopped working sunday and it's getting pretty cold in here. could someone come fix it this week? I'm around weekday evenings, any evening works for me, just let me know when. thanks! :)\n\njordan"
    ],
    [
      28,
      "Declining a client's extra request outside the agreed scope",
      "Hi Laura,\n\nThank you so much for reaching out about the additional dashboard! I really appreciate you thinking of us, and it's great to hear that you're finding the work we've done so far valuable enough to want more of it. Working with your team has been a real highlight for us.\n\nI did look into it carefully, and unfortunately the dashboard isn't part of the scope covered by our current contract, so we aren't able to add it as part of the existing work. I'm sorry I can't give you a simpler answer there.\n\nThat said, we'd genuinely love to help with it. We'd be very happy to put together a separate quote for the dashboard, and I can get that to you quickly if you'd like to move forward.\n\nI also want to reassure you that everything we're currently working on is still right on schedule, and this won't affect our timeline at all.\n\nThanks again for your trust in us and for such a great partnership so far. I really look forward to hearing your thoughts!\n\nBest,\nJordan",
      "Hi Laura,\n\nThanks for your message about the additional dashboard. I looked into it, and unfortunately it isn't included in the scope of our current contract, so we aren't able to add it as part of the existing work.\n\nWe'd be happy to put together a separate quote for the dashboard, though. If you'd like to go ahead with that, just let me know and I'll send one over. If it helps, I can also walk you through what would be involved.\n\nIn the meantime, the current work is still on schedule, and this won't affect our timeline.\n\nThanks,\nJordan"
    ],
    [
      29,
      "Apologizing to the team for an error in a shared report",
      "hey team, I'm so sorry!! :( tuesday's report had the wrong quarter's numbers, totally my bad. corrected version is attached. I added a check so it won't happen again. thank you all for being so patient with me, you're amazing!! :)\n\njordan",
      "Hi team,\n\nTuesday's report had the wrong quarter's numbers. The corrected version is attached. Use that one and discard the original version you received. Check any numbers you already copied from it. I've added a check to make sure the quarter is right before any report goes out again.\n\nJordan"
    ],
    [
      30,
      "Apologizing to the team for an error in a shared report",
      "hey team,\n\nso sorry everyone, I messed up tuesday's report :( I accidentally pulled the numbers from the wrong quarter, which is totally on me. I've attached the corrected version, so please use that one instead of the old one.\n\nto make sure this doesn't happen again, I added a check that compares the quarter in the data against the quarter in the report before it goes out. so it should catch this kind of thing from now on.\n\nreally sorry for any confusion this caused, and thank you all for being so understanding about it. you guys are the best!! :)\n\njordan",
      "Dear team,\n\nI sincerely apologize for an error in Tuesday's report, which contained the wrong quarter's figures. The corrected version is attached. I have added a verification check to prevent this from happening again. Thank you all so much for your patience and understanding.\n\nWarm regards,\nJordan Lee"
    ],
    [
      31,
      "Asking a professor for a recommendation letter",
      "hi professor chen!!\n\nhope your quarter's going well :) I don't know if you remember me, but I took your statistical learning class last spring and ended up with an A, which I'm still really proud of lol. it was honestly my favorite class I've taken here. the way you explained everything made the material actually click for me, and it's a big reason I got interested in research at all.\n\nso I'm applying to a summer research program and I was wondering if you'd be up for writing me a recommendation letter?? it would honestly mean the world to me, since your class is the one that got me excited about this stuff in the first place.\n\nthe deadline's march 1. if you're up for it I'll send over my cv and my statement so you know what I've been up to and what the program is about.\n\ntotally get it if you're super busy right now, and either way thank you so much for everything you taught us. your class made such a difference for me!! :)\n\njordan",
      "Hi Professor Chen,\n\nI hope your quarter is going well! I took your Statistical Learning course last spring and received an A, and it's honestly been my favorite class so far. It's a big part of why I'm now applying to a summer research program.\n\nI'd be so grateful if you'd be willing to write me a recommendation letter. The deadline is March 1, and I'll gladly send you my CV and personal statement whenever is convenient for you.\n\nThank you so much for considering this, and for teaching such a wonderful course last spring!\n\nBest,\nJordan"
    ],
    [
      32,
      "Asking a professor for a recommendation letter",
      "Hi Professor Chen,\n\nI took your Statistical Learning course last spring and received an A. I'm applying to a summer research program, and I was wondering if you'd be willing to write me a recommendation letter. The deadline is March 1, and I can send my CV and statement. Thanks for considering it.\n\nBest,\nJordan",
      "Hi Professor Chen,\n\nI hope you're doing well. I took your Statistical Learning course last spring and received an A. I'm applying to a summer research program, and I'm writing to ask whether you would be willing to write a recommendation letter for me.\n\nYour course was the one that got me interested in research in the first place. The way it connected the theory to real data sets made me want to keep working on problems like the ones we saw in class, and this program would give me the chance to do that over the summer. Since you saw my work closely during the course, I think you'd be able to speak to it well.\n\nThe application deadline is March 1. If you're willing, I'll send you my CV and my personal statement so you have the full picture of what I'm applying for and what I've done so far. I'm also happy to answer any questions or meet during office hours if that would be helpful.\n\nThanks for considering this.\n\nBest,\nJordan"
    ],
    [
      33,
      "Asking a professor for a recommendation letter",
      "Hi Professor Chen,\n\nI hope you're doing well! I loved taking your Statistical Learning course last spring (and was thrilled to get an A). I'm applying to a summer research program and would be so grateful if you'd write me a recommendation. The deadline is March 1, and I'll send my CV and statement. Thank you so much!\n\nBest,\nJordan",
      "Hi Professor Chen,\n\nI hope you're doing well. I took your Statistical Learning course last spring and received an A. I'm now applying to a summer research program, and I wanted to ask whether you would be willing to write a recommendation letter for me.\n\nThe application deadline is March 1. If you're able to write a letter, I'll send you my CV and personal statement so you have more context on the program and on my background.\n\nPlease let me know if you have any questions, or if there's anything else that would make this easier. Thanks for considering my request.\n\nBest,\nJordan"
    ],
    [
      34,
      "Apologizing to the team for an error in a shared report",
      "Dear team,\n\nI apologize for an error in Tuesday's report, which contained figures from the wrong quarter. A corrected version is attached; please refer to it going forward. I have also added a check to prevent this from recurring. Thank you for your understanding.\n\nBest regards,\nJordan Lee",
      "team -\n\ntuesday's report had the wrong quarter's numbers, my mistake. the data got pulled from the previous quarter's file instead of the current one, so every figure in it is off. the totals and the quarter over quarter changes are both affected, not just a few numbers. don't use it.\n\nthe corrected version is attached. replace the old one wherever you saved it, and if you forwarded the old one to anyone, send them the new one. don't try to fix the old file by hand, just use the attached version.\n\nI added a check to the process. before a report goes out now, it compares the quarter listed in the data against the quarter on the report, and it won't go out if they don't match. that should stop this from happening again.\n\nif you already used numbers from the old report in anything else, like slides or your own summaries, go back and update them with the corrected figures. that's on each of you to check for your own stuff.\n\nif something in the new version looks wrong, tell me.\n\njordan"
    ],
    [
      35,
      "Asking a landlord to fix a broken heater",
      "hi mr russo,\n\nhope you're doing ok! just wanted to let you know the heater in my apartment stopped working on sunday. I've tried turning it off and back on and messing with the thermostat a bit, but nothing seems to get it going again, so I think something's actually broken. I also wanted to make sure you heard about it from me directly rather than finding out later.\n\nit's been getting pretty cold in here, especially at night and in the mornings. I've been getting by with extra blankets and a hoodie lol, but it'd be really great to get it fixed before it gets any colder out.\n\nwould it be possible to have someone come by this week to take a look? I'm around on weekday evenings, so any evening that works for the repair person should be fine for me. just let me know the day and roughly what time they'll show up and I'll make sure I'm home.\n\nthanks a lot, and let me know if you need anything else from me :)\n\njordan",
      "Hi Mr. Russo,\n\nThe heater in my apartment stopped working on Sunday, and it hasn't come back on since. The apartment is cold, especially at night and in the morning.\n\nI need someone to come and repair it this week. I'm available on weekday evenings, so please schedule the visit for an evening and let me know what day and time to expect someone. If the repair person needs access to anything specific, tell me ahead of time so I can have it ready.\n\nPlease confirm by email when the visit is scheduled and who will be coming.\n\nJordan"
    ],
    [
      36,
      "Telling group project teammates the project is behind",
      "Dear team,\n\nOur presentation is scheduled for one week from today. At present, the slides are approximately half complete, and we are behind schedule.\n\nEach member is required to complete their assigned section of the slides by Sunday. Sections should be added directly to the shared slide deck in the agreed format. Incomplete sections will need to be addressed before we can rehearse.\n\nI propose that we hold a call on Monday to review the full presentation and assign any remaining tasks. Please confirm your availability for Monday and indicate a time that works for you.\n\nRegards,\nJordan Lee",
      "Hi everyone,\n\nJust a heads up that our presentation is in a week and the slides are only about half done. Could everyone finish their section by Sunday? I'd also suggest a quick call on Monday to go over everything. Thanks, everyone!\n\nJordan"
    ]
  ]
};
}
