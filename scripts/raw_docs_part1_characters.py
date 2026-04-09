"""Raw Star Wars source documents - characters.

These are short encyclopedia-style entries written from general knowledge
of the Star Wars universe. The content will be passed through the term
replacement script (build_knowledge_base.py) to produce a fictional
'Aetherion Cycle' corpus that the LLM has never seen.
"""

CHARACTER_DOCS = {
    "01_darth_vader.md": """# Darth Vader

Darth Vader is one of the most feared Sith Lords in the galaxy and the
right hand of Emperor Palpatine. Born as Anakin Skywalker on the desert
planet Tatooine, he was discovered as a child by the Jedi Master Qui-Gon
Jinn, who believed him to be the Chosen One prophesied to bring balance
to the Force.

Anakin Skywalker trained under Obi-Wan Kenobi and became one of the most
powerful Jedi Knights during the Clone Wars. His secret marriage to
Padme Amidala and his fear of losing her drove him toward the dark side.
Manipulated by Palpatine, Anakin turned against the Jedi Order during
Order 66 and was gravely wounded in a duel with Obi-Wan Kenobi on
Mustafar.

To survive, Anakin was encased in a black life-support suit and became
Darth Vader. He served the Galactic Empire as its chief enforcer,
commanding Star Destroyers and hunting down surviving Jedi. Vader
eventually redeemed himself during the Battle of Endor by killing the
Emperor to save his son Luke Skywalker, dying shortly afterward.
""",

    "02_luke_skywalker.md": """# Luke Skywalker

Luke Skywalker is the son of Anakin Skywalker and Padme Amidala, twin
brother of Leia Organa, and the Jedi Knight who led the final defeat of
the Galactic Empire. He grew up on Tatooine as a moisture farmer under
the care of his uncle Owen and aunt Beru, unaware of his heritage.

At the age of nineteen, Luke met Obi-Wan Kenobi and received his
father's lightsaber. He joined the Rebel Alliance after stormtroopers
killed his family, and took part in the Battle of Yavin, where he fired
the shot that destroyed the first Death Star, piloting an X-wing.

Luke later traveled to Dagobah to train under the ancient Jedi Master
Yoda. During the Battle of Hoth, he helped the Rebellion evacuate, and
on Cloud City he confronted Darth Vader, who revealed that he was
Luke's father. At the Battle of Endor, Luke confronted the Emperor and
his father aboard the second Death Star. He refused to turn to the dark
side, and his compassion brought Anakin back from darkness. After the
war, Luke became a Jedi Master and attempted to rebuild the Jedi Order.
""",

    "03_leia_organa.md": """# Leia Organa

Princess Leia Organa is a senator of Alderaan, leader of the Rebel
Alliance, and later a general of the Resistance. She was the adopted
daughter of Bail Organa, though her true parents were Anakin Skywalker
and Padme Amidala. Leia is the twin sister of Luke Skywalker.

As a young senator in the Galactic Senate, Leia secretly worked with
the growing Rebellion. She was captured by Darth Vader while carrying
the stolen plans to the first Death Star, and her home planet Alderaan
was destroyed by the Empire as punishment. Rescued by Luke Skywalker
and Han Solo from the Death Star, she became one of the most important
figures of the Rebel Alliance.

Leia took part in the Battle of Hoth, was held captive by Jabba the
Hutt on Tatooine, and fought alongside the Ewoks during the Battle of
Endor. She married Han Solo after the fall of the Empire and gave birth
to a son named Ben. Leia was also sensitive to the Force, and trained
briefly with her brother Luke as a Jedi.
""",

    "04_han_solo.md": """# Han Solo

Han Solo is a Corellian smuggler, pilot of the Millennium Falcon, and
one of the heroes of the Rebel Alliance. Before joining the Rebellion,
Han ran cargo for crime lords such as Jabba the Hutt and was famous for
making the Kessel Run in less than twelve parsecs.

Han met Luke Skywalker and Obi-Wan Kenobi in the Mos Eisley cantina on
Tatooine and agreed to transport them off-world. Alongside his Wookiee
copilot Chewbacca, he helped rescue Princess Leia from the Death Star
and later fought at the Battle of Yavin.

Han fell in love with Leia Organa during their escape from the Battle
of Hoth. He was later frozen in carbonite on Cloud City and delivered
to Jabba the Hutt, until Luke and Leia rescued him. At the Battle of
Endor, Han led the ground assault on the shield generator that
protected the second Death Star.

After the war Han married Leia and they had a son. He continued to fly
the Millennium Falcon, and in his later years fought against the First
Order before being killed by his own son, Kylo Ren.
""",

    "05_obi_wan_kenobi.md": """# Obi-Wan Kenobi

Obi-Wan Kenobi, also known as Ben Kenobi, was a legendary Jedi Master
who served on the Jedi Council during the Clone Wars. He was the
apprentice of Qui-Gon Jinn and the teacher of Anakin Skywalker. After
Anakin fell to the dark side, Obi-Wan defeated him in a duel on the
lava planet Mustafar and left him for dead.

Obi-Wan went into exile on Tatooine to watch over the infant Luke
Skywalker. For nearly two decades he lived as a hermit under the name
Ben Kenobi, until the day he met Luke again and began his training as a
Jedi. Together with Han Solo and Chewbacca they traveled to rescue
Princess Leia from the Death Star.

Aboard the Death Star, Obi-Wan confronted his former apprentice Darth
Vader one last time. He allowed Vader to strike him down, becoming one
with the Force so that he could continue guiding Luke as a Force
spirit. Obi-Wan later appeared to Luke on Dagobah and on Endor,
counseling him until the final fall of the Emperor.
""",

    "06_yoda.md": """# Yoda

Yoda was a Grand Master of the Jedi Order and one of the most powerful
Force users in galactic history. A member of an unknown species, he was
small in stature, green-skinned, and over nine hundred years old at the
time of the Clone Wars.

Yoda trained Jedi for centuries, including Count Dooku and Mace Windu.
He sat on the Jedi Council and led the Grand Army of the Republic
during the Clone Wars. After Order 66, Yoda dueled Emperor Palpatine in
the Galactic Senate chamber and, failing to defeat him, went into exile
on the swamp planet Dagobah.

For decades Yoda lived alone in a hut in the Dagobah swamps, meditating
and preserving the ways of the Jedi. When Luke Skywalker arrived on
Dagobah at the urging of Obi-Wan Kenobi, Yoda agreed to train him as a
Jedi. Yoda taught Luke lessons about the Force, patience and attachment.

Yoda died peacefully of old age shortly after confirming to Luke that
Darth Vader was indeed his father. Upon his death he became one with
the Force, and later appeared to Luke as a Force spirit.
""",

    "07_emperor_palpatine.md": """# Emperor Palpatine

Emperor Palpatine, whose Sith identity was Darth Sidious, was the
founder and ruler of the Galactic Empire. He was the apprentice of
Darth Plagueis and the master of Darth Maul, Count Dooku, and later
Darth Vader. Before becoming Emperor, he served as a senator from Naboo
and rose to the position of Supreme Chancellor of the Republic.

Palpatine secretly orchestrated the Clone Wars, manipulating both sides
in order to consolidate his power. As Chancellor he persuaded the
Galactic Senate to grant him emergency powers. At the end of the Clone
Wars he issued Order 66, which commanded the clone troopers to turn
against their Jedi generals, killing most of the Jedi Order.

With the Jedi destroyed, Palpatine dissolved the Republic and declared
the First Galactic Empire, naming himself Emperor. He ruled for more
than two decades with Darth Vader as his enforcer. Palpatine was
eventually killed at the Battle of Endor aboard the second Death Star,
when Darth Vader threw him down a reactor shaft to save Luke Skywalker.
""",

    "08_chewbacca.md": """# Chewbacca

Chewbacca, nicknamed Chewie, is a Wookiee warrior from the forest
planet Kashyyyk and the loyal copilot of Han Solo aboard the Millennium
Falcon. Wookiees are a tall, furred species known for their immense
strength and their use of bowcaster weapons.

During the Clone Wars Chewbacca fought alongside Yoda at the Battle of
Kashyyyk. Later, he was freed from slavery by Han Solo, and the two
formed a life debt bond that kept them as partners ever after. They
became smugglers, often working for crime lords such as Jabba the Hutt.

Chewbacca joined the Rebel Alliance alongside Han, taking part in the
rescue of Princess Leia from the Death Star, the Battle of Yavin, the
Battle of Hoth, and the Battle of Endor, where he helped capture an
Imperial AT-ST walker. Chewbacca wielded a bowcaster that fired
energized quarrels and was famous for his temper over losing games of
dejarik.

After the fall of the Empire Chewbacca continued to fly the Millennium
Falcon and later joined the Resistance against the First Order.
""",

    "09_boba_fett.md": """# Boba Fett

Boba Fett is a legendary Mandalorian bounty hunter, an unaltered clone
of the bounty hunter Jango Fett, who raised him as a son. Boba was
created on the cloning world of Kamino as part of the same project that
produced the Grand Army of the Republic, but unlike the other clones he
was never trained as a soldier.

Boba inherited his father's Mandalorian armor and ship, Slave I, after
Jango was killed by Mace Windu during the Battle of Geonosis. He grew
up to become one of the most feared bounty hunters in the galaxy,
working for the Hutts and for the Empire.

During the Galactic Civil War, Boba Fett tracked the Millennium Falcon
from Hoth to Cloud City, where he collected a bounty on Han Solo, who
was frozen in carbonite and delivered to Jabba the Hutt. At the battle
above the Sarlacc pit on Tatooine, Boba was knocked into the creature's
mouth, but he survived and later returned to Mandalorian society.

His armor is made of beskar, a nearly indestructible Mandalorian metal.
""",

    "10_ahsoka_tano.md": """# Ahsoka Tano

Ahsoka Tano is a Togruta Jedi who served as the Padawan of Anakin
Skywalker during the Clone Wars. She was assigned to Anakin by Yoda,
and the two formed one of the closest master-apprentice relationships
in the Jedi Order. Her lightsabers were green and later white.

Ahsoka took part in many battles of the Clone Wars, fighting against
General Grievous, Count Dooku, and the Separatist Droid Army. She was
eventually framed for a crime she did not commit and, although
acquitted, chose to leave the Jedi Order, disillusioned by the
Council's willingness to abandon her.

Ahsoka survived Order 66 because she was no longer a Jedi. She went
into hiding, adopted the codename Fulcrum, and secretly helped the
growing Rebel Alliance. She later confronted Darth Vader on Malachor
and learned that her former master had become the Sith Lord.

In the years after the fall of the Empire, Ahsoka continued to train
Force-sensitive beings and searched for the lost Jedi Ezra Bridger.
""",
}
