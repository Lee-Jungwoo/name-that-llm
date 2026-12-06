# v16-H2 측정 셀: 행 id(h2_rows.py) + H11 토크나이저 대조 값 + h2_measure.py 원문 (md5 13ddf69251a0c354d7434685f5a7e222)
F0_IDS = ["005a19083eae", "016063f5ba29", "018b5e011a51", "0214afd14c11", "02b9b5daabe6", "032c15c0abec", "03c0d88029e2", "042bd88f9eeb", "0433628fedae", "04e38dc0b5c5", "050bfca264cc", "06441208f3b0", "06606903cea3", "0663836c7892", "06a4fbc2d36c", "06a94bde4ad3", "06fd5515553a", "07f409f75b21", "081237447f0c", "081ef1313326", "08505d831bae", "08c90e12677b", "0959253d546b", "0b59b36ca0db", "0d0904188f8e", "0d3000d2175c", "0ea416e2251a", "0ec4c0667cca", "0ede7d220d18", "0eded30d7aa6", "0eecf3767d73", "0f1b9785febd", "0fa6c2c8eec7", "0ffa23329f30", "10734f1aaaa7", "1152986dd234", "11770123c25d", "11839b25436c", "120b51d3b72b", "1249f0d13849", "1375a41c25e2", "138f10a017dd", "1393dc7491bb", "141cb12fd04e", "1482b33bbbd3", "14a5f570910d", "15521caa1663", "1649aa8dd59d", "1718c8a762f5", "17869cd692ee", "17bef92191b6", "17e99c54eb61", "1847cb97f8ac", "1895a8b488e8", "1aed420734ab", "1b25b08dde25", "1c1261bca66b", "1c92caa8f6c6", "1d7aaa83e17a", "1d8c23e637e8", "1dfcf2f62bc3", "1e24e46b4ac5", "1e99a2d3ab81", "1ea1e928eabe", "1ee3ccd66ea0", "1f0a576e0c7a", "205e82028d70", "20a40a0a16d9", "216fcb0c3124", "21ef429c2448", "225d0d7dd4f1", "228cd7ee6db4", "22b5b7b55b12", "2397232a6c8d", "23ed532ce2aa", "2407cd15b024", "251e20802938", "25c1367a3b2f", "25f758b824df", "267fb10831e6", "269cc4dd9e39", "26cdc7c4a2d0", "26d554a42172", "27ae94a65382", "28fca23bde64", "29a16c36badc", "2b17c5c7c7aa", "2b4c16598e0a", "2b5d7757d9e4", "2bef1bed9374", "2c05c2ab6940", "2c318c759180", "2ca762dd6893", "2cac1f1444e8", "2cfc961d4ca5", "2d0497e52311", "2e1120857af4", "2e5bd3466ebb", "2efea1a1ac95", "2f1e21785aa8", "2f3f544ec499", "2f5ca36b8e33", "2fae619734c1", "2fd9293455fe", "308927d2cd4e", "325fa3fd97dc", "332f60477857", "33f212f2ee7c", "3539b91f3eee", "35d74a866e45", "361cc72ec05b", "3637b0b3227d", "365f33009e27", "3705dd46fb93", "370c6ded5328", "376b6c1bde30", "38bddf0035c4", "3906edac71de", "391b4a5251a8", "3921ed4a3a1f", "396a5e41c431", "39b91c618fdf", "3a37f4ad7b75", "3a6987de1805", "3b2a05a616fd", "3b30a59f20d4", "3b4934fac059", "3c9f5702253f", "3d3398b0bd39", "3dbc227ea0a2", "3dd320f7b41c", "3f57e2373523", "412157d78c13", "4253d81cf6bc", "44844f30add2", "44d4d6e504de", "44f0e29b2f70", "458803bad50e", "46d6b2747c0a", "4772aab9a6e5", "478c3b1c15b5", "478e27479e0e", "47bddc031e90", "48d1280b660c", "490ee4d93833", "49a0729c3515", "4a203cbf2d2c", "4a4115b73693", "4a4c780ed951", "4a974f4a365c", "4b166665fbc7", "4c2cec8f2c3d", "4c6e633021c2", "4c852b180047", "4cc61e1b9f1d", "4e010c857a3f", "4e50547116c4", "4eab232b28fa", "4f967d029538", "500f17f53ae3", "50552c2afd88", "50bd8da8d25c", "50eee5659ac0", "5128922745fa", "518588f30125", "518e41acecd4", "520b3e8e41c7", "522e0803b053", "52885bea3def", "532416986bfa", "534e76f7e5fb", "542f1efb3790", "5458cffec563", "5498af326141", "5539ecd38f02", "5570ce2b34f6", "56255ef5bb3e", "5747bcc6404e", "595dbc1b0fb9", "5a7e04a02432", "5ac50f65ad35", "5b52b6e37fff", "5be24a8bac58", "5c017d46a303", "5c03aeb78988", "5c38e1d2cc95", "5cc9d1157b59", "5cfbcf9f9794", "5dc4d88c66dd", "5eeb8a21c882", "5f39545ce202", "5f78732a806e", "6115b51f102a", "6198ca420035", "61ee84c999c5", "626e47bcb72e", "62cb74ffedd1", "62db366ff546", "6365827f825f", "642087509d45", "645d749683fb", "6485547fed86", "64f622da10c6", "652bb0c1942b", "655318aa6f4a", "662903a87a5c", "6631305e0837", "664dd5a988b6", "675cb9064a4e", "678429f81a18", "684999e55269", "684d6e83ff67", "690c8c8447ff", "69f64e03e371", "6a76e327a8ba", "6b3878aad443", "6be7cfdcb0ed", "6c28626898fa", "6c81bae6a62d", "6d3d498070f0", "6e4f3d0d21cf", "6e8b5e4b3d68", "6ec853cb8e9f", "6f82ee0a8d9e", "70617dae3b30", "70e6612eb00e", "71873700a6e0", "72135e2c2506", "72ab2dd56bb3", "72b1de21f21a", "72b6185d30a9", "73138fa4e741", "7369766be464", "7429e7c11629", "7449b7a7b02f", "74b6578fc690", "75699e148eb4", "763c8c58abfd", "764a83d198ec", "76914d0ec2df", "76c8ca4a843d", "77101f6e042d", "774f775a8bf0", "78ad8efffd2b", "793349c7e4b0", "793c68d9ca86", "79e755a4676a", "7a04905606d3", "7aba9e746448", "7b484256b065", "7bdadbe0b5d0", "7c902d723d44", "7c9c04c6ba95", "7d16c3233822", "7d56ba26d184", "7dddc66b8957", "7e78f4a7955c", "7ed463c8037b", "7ed5d6538654", "7f90a37b3be6", "7faf6c0ff285", "80017f709827", "80597873671a", "8139cfa4ea13", "816fb7949c70", "81a201144c3e", "81be69ca28ba", "81c2493c2b73", "8200ec5bbef0", "83e241a8c9b2", "83f5ca9432ef", "846e9e1fdcdd", "84da4bacb5c2", "856f184d06c4", "857e985c29d6", "85f9055dfe20", "867584e134a6", "86a30fd1fa53", "86d53eb4eac9", "86f5df290e0e", "870d3c498bc8", "87260a8ef8ed", "8751aef7d143", "87906f663688", "8835cf8a2ec6", "8854f69d6a12", "8950e47cb1fc", "895a62e6d0ea", "8a0de2d16a53", "8a5eb0ad17e4", "8ba643fc7ec9", "8bb84687814f", "8c43615fb687", "8c6656f07e70", "8c9c1d2ddfbe", "8cbf2280844f", "8cd9b1d040a0", "8d6f307c17a9", "8d9a3f6125dd", "8dbb88481167", "8e5139efbf72", "8f39914a6d3a", "8f8e30aa97bb", "8fcc633bb35b", "90555da599e5", "90bdb8e7f078", "90f82ddae2ab", "9170ec895d00", "918cbf8dd789", "91a189ef0a4c", "91ce68c1c2f3", "92295a4896d8", "925cc7b663a2", "92648620ccc7", "92df206d66c0", "943a5a365020", "950981db298a", "961b1d8cb766", "96c4a755994b", "9714de896a35", "97887dd87795", "97b870807d44", "98a89d9f7c89", "98ea5cffbce0", "9af6e78eb9a8", "9b4ba718fdd8", "9bacae2e38c8", "9bcfe43fe501", "9bd5789acf9a", "9c12485e26ba", "9ce38a117bef", "9f6c5f89f71d", "9fbc0bdd15f1", "a0741dc73b06", "a15ff84c3735", "a179004ab0b8", "a21d05e00722", "a2c3d46b07c6", "a2f0d56a297f", "a31835ac1877", "a330809e453a", "a3cc09b0479d", "a485038b0f56", "a49b6ffd05e5", "a5a2d27a52fb", "a5c2c2378de6", "a5f99d5a99dc", "a872f101f030", "a877f155b50d", "aa9b2904af1c", "ab6d7c0ff501", "ac6f983c2b77", "accc5be8d921", "acdae2b5615c", "ad369bafb1ac", "adaf1d14b287", "ae014ec20eaf", "ae1b343e869c", "af902e2cc6a9", "b10db01c8dba", "b1917b364b1d", "b271a81ec0a5", "b30de33d5e4f", "b323aaece2f7", "b36820d0d459", "b3df2706fd46", "b4253d7cb9bd", "b44406ec37d7", "b58f6cdd0114", "b58f9723ee6d", "b5b93079c960", "b636819d52db", "b6b3cc874fb2", "b6dbe217bbb1", "b701f313f6a6", "b78f00df92bf", "b89626fe9028", "b8a9f94a3086", "b90fc0b9e6af", "b954dd40b7e6", "b9d2aeae0053", "ba0e48ef6a10", "ba12c5d42e74", "bb4918792866", "bb93e9ce7940", "bc1c93e9366e", "bc2a552048ee", "bc6ccf5306e8", "bcf088b8948e", "be0c90cfe7e1", "be566b8f1e35", "be7776510a9a", "bfa82ed05047", "c04b34255c4b", "c0b31d750a32", "c23d57dc401c", "c2806635a123", "c2cdbc24ed67", "c36b6a681198", "c37d7210e253", "c3c7286c7f71", "c474abab7004", "c4f429ce5209", "c5aea29bedef", "c68b6c3f4c6a", "c6e1ed4ca9f9", "c6ffc5192bfd", "c7a9b64d0f22", "caeb697aaa2a", "cb67ecf221a3", "cb73230e998c", "cba8687f5e18", "cc377720d306", "ce052868a394", "ce34cda1ab7f", "ce64e26cf65f", "ce921848cbbe", "ceb988095704", "cf04fc80233d", "d08d210a6bfb", "d10a7051815b", "d1998fe0fc5f", "d28ff242827e", "d2eb56338ba1", "d37090618f6b", "d39ccea373c0", "d47a85d4c54f", "d52bc7b9ac5d", "d5665b99d56d", "d583ddf63b10", "d5e2ce4f0ba4", "d5ef823b863c", "d63996430ed0", "d64322452256", "d66bca0a1674", "d7424a0fc711", "d82fdd28be4d", "d84c838e875e", "d8f672a811a1", "d984fa3331cd", "d9a7991e2d15", "da3aff01a641", "da41953a6519", "dae024541015", "db5b6a2b3a3c", "dbdb1e07bf5a", "dcf6a320bf86", "dd02f55e1a64", "ddc65765ec98", "dde149755d90", "de15dc1498a1", "de910a9574c3", "debc1a6ca567", "df0b9b51fe12", "df72e4ac0b24", "df886c82a096", "dfb0cb4aab0c", "dfd30d6a1d34", "e096e9958b1f", "e11456415199", "e169f328516d", "e16c3e4632cd", "e194772a6622", "e1f420dd034b", "e21d7a90eb0b", "e263781a3239", "e34c65f4bd82", "e36f3339ebda", "e44b3d27b610", "e4587b924a37", "e4eda9323e11", "e53dd5aaf5c9", "e54ad89e8bb0", "e5fbf112efc2", "e73a1e6141ba", "e789895ca549", "e7a918b3c22b", "e80fcf565de4", "e84add4bc19b", "e8f2dd638713", "e9ac83d116f1", "e9b931ba29e9", "eb9ebd034df9", "ec13c5b48977", "ec402b924caf", "ec5b8bca91b4", "ec8352804a0d", "ecb4e9a8a9f6", "ed73482521cc", "edf8d8c0076b", "ee52bf246852", "ee73d9b37f1b", "eedf88132da9", "ef76d15667e3", "efc552d84ffe", "f08f8653eddb", "f1a6f8a80dcc", "f1e87992700f", "f25432901e2e", "f2832f55aa8c", "f2c97b214ede", "f2caacecc495", "f31362988dc2", "f32a842d942b", "f3bd0689be18", "f3e3d3d9b39c", "f4af707e3b05", "f524aa5e008e", "f55ac93f7f1c", "f5f8c20330bf", "f62eec07d82c", "f639a9d23267", "f6ea13c21c0f", "f7469b76cde4", "f74775dddfee", "f76e637a8a8b", "f89858c58633", "f899b03c6fba", "f8c152e930ef", "f948704c62a2", "f95eb3f115f7", "f9dfd4739c0a", "fafbb5a8bf4c", "fb07ed3f0ede", "fb26404a0468", "fc0a9d0b85e1", "fc7147c8fa09", "fcc203926a20", "fd3b972557d5", "fd9d3534199b", "fda84daa4bf2", "fde07ec97c18", "fde38289c3ce", "fe0d803e8e69", "fe2662b018cf", "fe7fdf22bc82", "fe8e8f82d661", "fed44becd69f", "fef0d2a074ea", "ff015bd1745b"]
OTHER_IDS = ["0018b3765972", "00d3e8c92596", "010b4f492abc", "0149bc156d4e", "014fcc7128fb", "016f17711735", "01b5eec535ac", "01e81e2b0197", "022da1d10419", "0267628c9cfd", "030145156daf", "0319cf941fdc", "0324d70bc185", "03293c742476", "04815f740a7a", "0487bc7d2e28", "04a9c809ad84", "04ae94a1852c", "050837aef9a3", "055db27df510", "05fd45356e2b", "07497c674f0f", "074bbaf9db24", "077cacedfe42", "079b7e92792c", "07a15b7b4560", "07bdcbaafbac", "07c9e7e64c4b", "07d84cd0a466", "0859f25860ff", "0880a6c597d1", "088c48fc5a5d", "08c19ca83752", "0994248d255d", "0a9fedaac247", "0b228a1654e1", "0b7939380dd5", "0b9b49be1ce5", "0c244cdd8949", "0c2f3b541165", "0c38e73faa53", "0c5d4398a954", "0c9e6f24f550", "0d0238d265ae", "0d1a676bdffb", "0db208dbdab3", "0dfbaebb0e99", "0e585a033c07", "0ebadec0ddf4", "0f5fa62977aa", "0f60bb71f69f", "0f8c1f908643", "0fa4ba4e39c6", "0fa86455a28c", "0fa957d51253", "100a44b50502", "103c4b3cb7fb", "1083cf292e00", "11c4d387cf45", "1206a8856124", "121823684cf8", "125a9f17fa51", "1270a25e1d7b", "1275d7931666", "13054f4d6462", "13a0686005b4", "13e6d5b5714d", "145abfe0654d", "149d6d227d64", "14f02c878633", "151cdebcaf50", "156e486b986b", "15b1d592d26d", "164f17cde066", "172010a98047", "17283f864f8d", "17655fa1eb21", "17b207b0ab85", "183e119211dc", "185672d16715", "18b8d91e2065", "191a9c01dd35", "194bac934dcc", "1974d4e8fbb0", "19a1b858b379", "19b5f954f562", "19d687a0b0fd", "1a2060f80a6b", "1a2a29cd13bd", "1a6913ea9402", "1a6ecc8f3728", "1a80e8f9971c", "1abafade9013", "1adeeb0aa0e3", "1b587ecedcfc", "1b5e32d2b8a6", "1b8280851fcf", "1bbff0b70184", "1bf369e7caec", "1c8ed66b0a7e", "1ce5ab359716", "1d414e46febb", "1d50e7db2a07", "1d9f8b7cb49b", "1dc8b1aca1dd", "1dfb0d7ccc4a", "1e0c50c5492f", "1e1a9474c044", "1e7c4b294ae6", "1f317e09e595", "2070d5792f08", "215c3432707d", "21fa0a2083d5", "2201b1ca8211", "2227a7a42f79", "2235f253b912", "2458ce66421f", "24596d606da3", "246837e9380d", "24bbe5247459", "24bf0654eb1d", "24d20a655ef7", "24d36ec3348c", "25204274346e", "255716779db2", "2565949f4c59", "25b996aeaadf", "25e8142fc679", "263827ac7cff", "2654b988ffaf", "267a04d60514", "26af2c0d895b", "26cbebe69d9e", "26ffda6df8db", "2767d0ace067", "2771107f015e", "27a377377a18", "27e916be5018", "27e9fcaf1ac3", "2862f848d6a9", "28caf9cf9b62", "28e35db152b1", "2902563da3cd", "295512dcbf29", "298a7388016e", "299c21f1afca", "29b9c4707f35", "29ece51cdac6", "2aa9cf50de8d", "2b196255f6eb", "2b1f4c4193ea", "2b9a4f6d78b4", "2baccb5c1c88", "2bbe9807664a", "2bfb69367fa3", "2c0fe09d3575", "2c10b3024c5c", "2c303cfba665", "2c63f287863a", "2c6be20162bd", "2ced779b3235", "2cf709364372", "2d4748c2c63a", "2db243903ac6", "2dc574b09e59", "2dcc03671b15", "2dcd9056a0c0", "2df1c8cca6c0", "2e2585d13454", "2e68586089e3", "2fc5ccb55133", "2fd365d672c4", "3016a0ae52b4", "301de6163e1e", "30407f196ede", "306506de6bb3", "30b3e185f03c", "3109eafaad4c", "312c02b7e128", "3164365b3bfc", "316d8e647135", "317d08569390", "31f2a9115786", "3209e8bb4565", "3228ce12ccff", "32b2bda0141e", "32d1a5ffffcb", "32efb2f508a1", "33646805b3c2", "34437cec3b7d", "34751a2d1cbc", "3481c5274ba9", "34fea1dda8ac", "352c7500b47b", "357238fd910c", "35991ba25829", "35c3137e866f", "3635ab0f7cc9", "364c151824f9", "366a844b4ef9", "36ab818e8dfe", "36b303071955", "37aff98914c9", "3809ac7f6ab5", "38550e47739f", "3a0a1be872cc", "3a1109d204a7", "3a26126e648e", "3aa6a6f37d00", "3abc8b8fa3b3", "3bac62ad3fc4", "3bf3de4e8f9c", "3bf62efcdb85", "3c795456d75b", "3c8398aae874", "3cbd770e39ba", "3cdf18ddf73d", "3d08627b3dac", "3e07834f0360", "3e70864eb8c4", "3eb8d9587c52", "3ec79a236444", "3edfd122fe96", "3eec64da4bd6", "3ef47e68cc56", "3fb166fcad94", "40223d82dd67", "4045787bdf8d", "40a160b96b03", "413bbbbab55c", "4143d9938924", "41c4f181e4bf", "42318c47a990", "425c0e27f253", "42621fecd3e4", "428e0af3b8a6", "428e494d28e0", "43686820c094", "439a13806422", "43d4e6ccaffa", "43f337388fb4", "44633a9c8403", "44ccba12e7b7", "44ea099ef8e4", "4512bdcb758c", "454fc2e4a4f1", "45c98d6c9bcf", "4627973c538c", "462d342257e2", "46606fa0ef6a", "46b9cedf4627", "46d022892100", "46e332753af4", "46e6180e4dcc", "471e941fc5a8", "472fcb579877", "4773a5977f47", "4776b442ffd3", "47e2db211cca", "481d2dc9426e", "48207e695305", "4850bb070471", "490f99bea577", "49297e30114b", "495c432410a1", "49a12a2c73aa", "49bd8c86a240", "49da005ce8a2", "4a2caf078aa3", "4a81e1b2cd48", "4a9b75c4fa18", "4ae6c6f97b58", "4afcb442a0e2", "4b28df4a91b5", "4b3a6cb02633", "4b49d97ec4f1", "4ba98db85cce", "4c4235c98f21", "4cf9025ec69e", "4d5cd1d3f8a7", "4d7baf004f10", "4dcf3f316bda", "4e2c924764ae", "4e3656e30a6f", "4e85bab2d711", "4eb8265a8d9f", "4eb988e8a0b2", "4f0ebd08ed41", "4f41f893b6ca", "4f4bd14f3709", "4f54b391a278", "4f8b590584c1", "4ff7bd8f685c", "506cc037e03d", "50b4ac778e06", "50e0fd2b183f", "51c8b92674ed", "51f630d5e11a", "52164b494f96", "52d11edd2bee", "52e088b609ce", "530ba671efc3", "53a3f0f280e2", "53be8c458906", "53c88b1f9eef", "53cac0452849", "53e447917c0e", "53eabc6499db", "53fdc7d43053", "540565c3be5b", "5581ff31a861", "55c77738e561", "55cf73815bba", "56041b4a75bd", "560f3a07e54c", "566a653936f4", "56ad78832648", "56b2afd34f63", "56e627ca6b7e", "57145890d6d2", "571dd8e6b866", "57869dc05c91", "57de7ab14ee8", "57f0ecf4943f", "5843df5c79cb", "587008d1a0b8", "5876b3ea6a76", "58796272402d", "58b994285688", "58d93e7ae78d", "594052a105c8", "59491d0898d9", "5977d18cba2c", "599664b94f29", "59d279848deb", "59e642634c96", "59f374c029ac", "59f38f29e4af", "5a9411dffff0", "5ad5a0214b61", "5b0512d1bc86", "5bc450bda4f3", "5bd39a0114af", "5c03576b2716", "5c6ffa43a3de", "5d44e7c14bb0", "5d54182583dd", "5d5994f66013", "5d60729c9863", "5d668a62821c", "5dc5d3f5581d", "5e11b62bc56f", "5e3344e590e0", "5e7c35058402", "5eb3dbbd8315", "5ed63f6dd1d0", "5ee8de14f1c0", "5eeafa1a7e81", "5f26133f4764", "5f3019fcc38f", "5f4f1e4872ab", "5f7c7ed0efb8", "5f7e5adb2b35", "601fbfc33d44", "605e39b01a0b", "6078a4010cc9", "60790b8958ef", "60bd0a3bf3f2", "61611f1aa5a7", "61714942b7a5", "619b9359acef", "61d107cbe080", "6226a37eda76", "62889d76520f", "62aea50b877d", "62bcf9f36522", "63668ec1081f", "6391f13e18f2", "642d0098494b", "64932ab97f61", "656967e474f4", "65989a9b96a4", "65cadb43a376", "65fbfc3875ee", "66243a2591c4", "665ae6f1a9d0", "667787e71542", "66cc4fbc709f", "673c7ca86ff2", "680f81d14694", "68ad31a00fc8", "68cc30247de1", "694068cdbf6c", "6a1bacde6fbc", "6a20f7f19b11", "6a3ba150de27", "6a7b1884b5e6", "6ae6faf59e30", "6af46413626f", "6b4b0ea4cb0f", "6b4d42ec2230", "6b528406063d", "6b57957ca863", "6b77c9f9a96d", "6ba3a5e959b4", "6bad12555521", "6bb4fc52bdb9", "6bdb19699b9e", "6beb26f4fedd", "6c684ac28a32", "6c8e91540cc2", "6cef7df4df76", "6d3da13ff9e2", "6d4bc94f316a", "6d9d030ce35c", "6eaf55607348", "6f08434ca6fe", "6f1abc30dec6", "6fc51978f9e5", "6fee3079acf3", "703d0fc69418", "7082a2c30b22", "70bca41dfdc8", "70ca9ff2a03b", "70ddb23cccfd", "70e4ed001991", "70f5dc70ce96", "7109662fd31e", "71b584430067", "71c1978bc064", "72a7c88f87dd", "73a4e459e8f6", "744988a64675", "74750b191b82", "7479af38ad07", "74bc07cf222b", "74c6724feb00", "7519d6d555ae", "75edb7864957", "75ef3b9a9331", "76315b97051d", "765e81808341", "7692aa9ae7cf", "76b5e408dfca", "77224ff1a380", "7899aebc76ec", "7899be155b33", "78edef61db06", "78fdae5c1544", "79167e97eb31", "79515c8c74de", "7977f1fc8530", "79788ce85e2a", "79cc731d5512", "79e501c0b519", "7a2381402f9e", "7a65e9521b02", "7a7444958446", "7a90af954db5", "7aa464f268bd", "7ad73cd32be6", "7af7c3073359", "7b11dd3b38bd", "7b62eb86245a", "7bd71aceaf56", "7d04084d5c69", "7d565d5ee375", "7e4dedf0a3f6", "7f2308d2e6ed", "7f46691926e3", "7f8774f2b295", "7f8e4e900a6d", "7ffd0eda2146", "801d58f1fc5a", "8035604fb38d", "805e41265305", "807778979797", "808ba165b2dd", "8097944012ec", "80a2dca62fa4", "81660f830676", "81b358ff021b", "81c62977ac5d", "81cf95acf213", "81ea246a252b", "82629f184a18", "826af1c10680", "8280378024f1", "82f47093723d", "8312c8912d16", "8319c348413f", "8322a0fbd795", "832773f8b2cb", "834629b37d7a", "83a6b473f73d", "83a95d3fa0bb", "847b3a8fc54d", "847f9e734466", "84c732ea3a52", "84cc1c0604b3", "85322cd01386", "854d87d6cbca", "855865713143", "85742dc3220b", "857db7e94cd3", "85e2fd6b254d", "85f5b4069e21", "85fd9d8987ef", "8622d9252d72", "86dce177b51a", "86f03f1040b9", "87336936142e", "8734624620c3", "873bc8509da7", "8754cabd09a8", "88ac56dd7111", "88ec3e3a3b39", "8903ee13395b", "891466a40217", "89344f253f29", "894471fc498d", "89d8382c8c70", "8a1eee84bfa5", "8a4dc95be5a2", "8a72d2302475", "8a8f16627c4f", "8b0d7c46fdda", "8b339a1999d7", "8b5f109da8b0", "8b819384aeb6", "8b9a6f89981c", "8bdc29951fee", "8bef7f443e04", "8c1fd77c643a", "8c6f46e6cae9", "8cd58965e573", "8d15e909fffb", "8dee43fdd1e5", "8e377b8de401", "8e4b9203aeb1", "8e6fae8979c8", "8ec539e9d5db", "8edeb69fdc0b", "8f280e3abbc6", "8f558af9f872", "8f5a5a482f44", "8f8180a784e8", "8fc583b26346", "8fde4dac4ef8", "9003cd62bfe4", "9019817d4296", "906e29f13e4d", "90916bb3075c", "90c7ae725776", "90ebf362aa8b", "9155ae9af567", "91777ab721f2", "91c870f56286", "927ce162f5be", "927db55dc6d1", "928526085040", "928785b2080a", "929a8ff4aea3", "929c7a9c7ace", "92f2d53dab77", "933188cd9771", "93aa02f1c0fb", "93be3dffdfa5", "93d0a53d6ecb", "941129c17bb2", "9422b76ee450", "9424526c3f20", "94415ce47ec0", "94b4862e2376", "94e0d26f650e", "94e45e234087", "954399dbedfa", "95441f16ba27", "95479852973b", "954bb19c9f9f", "961ff11e6d7b", "968c3c33d291", "96aebe84a2df", "97691bf86697", "978980ccca5c", "98f1fe1efcf5", "993292ea85c8", "994aaf258fcd", "99f05c111957", "9a06e3d9f691", "9a316ed9c2a0", "9a8479f23334", "9ab6c62dc12e", "9b1e4b0f7c84", "9b46cfe19257", "9b5e8fe6f4dd", "9b5f44324da5", "9b84928f46f1", "9b985531f7a2", "9ba9094d4929", "9baa7258356a", "9c94ec8d14bf", "9ca02a2c58f5", "9d021c4b9cbd", "9d3cbd169c62", "9dd5c95b4d7b", "9e6279158426", "9f0525f998c9", "9f11eaed2582", "9f34b95642d1", "9f4d6e04ea4f", "9f52c3575b02", "9f7b21ff7f6a", "9f85ca42c010", "9fab1b72db28", "9fe582ace63e", "9ffea88e798b", "a004d4d7f156", "a011dff6d7c3", "a02a3048d4d1", "a05290dd6911", "a14d7e1499bc", "a1660f8fdbf1", "a1723efe6bc5", "a19d42e32196", "a1a3c1670321", "a1de8eba707d", "a2ca2076246b", "a3252f9e82a2", "a3bcacceddb1", "a4084e6740f6", "a41dc9beb51b", "a45cd364068f", "a481188fc2c3", "a4d4dc2f86ee", "a581bc478b60", "a588aeb65488", "a5eb39dfbd43", "a6ddcc2805ad", "a71457fce350", "a758113dbdf7", "a7653b15b019", "a80271f8500d", "a861afb7d1bb", "a8f3a4e07c6e", "a90f88f19639", "a935c1dfde81", "a95e912614e3", "a9775872edf6", "a99605a496cb", "a9cd5322b8f4", "a9fbc364941b", "aa15fb384fda", "aa1ca4669e93", "aa2337a3fd7f", "aa9dd257b403", "aad431bc2167", "ab10e3df96ac", "ab13d66c7653", "ac6d8600c5d5", "ad2303a66b17", "ad6b55a045d0", "adb7d4b8a5c4", "adcc6cff0da3", "adf269acac5d", "ae502a011510", "ae88dc6bcfee", "aeafef3acfb5", "aec462c207d2", "aefcd0a0fedf", "af58de60bf12", "afebdd254e3a", "b043e3e8178c", "b069f8183269", "b07625445f80", "b0ede42bb45a", "b114ac3e777f", "b123b70e7f13", "b1448dbe0fa5", "b159e6d01158", "b172d4db3dbe", "b17660f3f40d", "b19145452f09", "b195674187d0", "b1e63aea1b60", "b20d2965da4e", "b2e8a5f19441", "b2f0a777a027", "b367cd07c802", "b38eccbe9eaa", "b39cb693e683", "b3afce225db9", "b3cb654f9ec6", "b3cce2cbcdbf", "b3ea0328fe78", "b415634c4cdf", "b44dada1d0cf", "b45cbfd39bfe", "b4779ff8fb81", "b479705f60ba", "b494432b2112", "b495938b635f", "b4c1a2d28c75", "b4c9cc954948", "b4d1bfbc82f3", "b4fed605b959", "b5591dfad328", "b5f9f32e793c", "b63e7a255355", "b697a58e0c04", "b745b0206dad", "b79cfd41eacd", "b7a55c6d7ba1", "b7d943015687", "b80df4959740", "b8460ad3ffcc", "b8466eeee10e", "b910fd48bd9f", "b931a4b74657", "b939ff60db4c", "b9ae5d39c90d", "b9b6bbb0c03f", "b9d7ed92bd7e", "b9f102f3629d", "b9f17ca1caeb", "ba8fe20e8b50", "ba9b0f2894d5", "badae679f2c0", "bae2b1b029a2", "bb17439a63a1", "bb4641543e4a", "bb50aea93542", "bb6e40cbf7d6", "bbd4ca5ff0b4", "bbe152bcea15", "bc005b69112b", "bcad1db91ac3", "bcdd3f39a7cd", "bcf6ef4aec60", "bd0c6a1d91ff", "bd438f7c5006", "bd9686531247", "be4157d15d99", "be4d597da698", "be74a0c3b4eb", "be8b87be11f9", "bec61058c67d", "bf1ec21eca47", "bf2c3940af2f", "bf41d4980d8a", "bf51ce28765a", "bf536b50806c", "bf921cdfba16", "bff592584e89", "c00c684cd272", "c086a718a031", "c14546a857e6", "c1478e6e7518", "c1a29c8ff9f2", "c2a73b34f308", "c2a9b545e9a1", "c3631020fb8e", "c36f5f9fa7ba", "c3ddf4f08536", "c3de0d2e2e45", "c3e4dcc080d3", "c3f6fe1274fa", "c41a25aff6c0", "c47dd80e0344", "c47f3c3c4ae6", "c4d63f265959", "c4d8abb2a4e1", "c4df1cae52bf", "c4f37e33dcc9", "c507d9698b18", "c550f2f970bb", "c570e323ea2c", "c58943e3f81a", "c58db03d11c7", "c5e492ded59c", "c60ba8259082", "c62c3d10a80a", "c62ec4ae4462", "c6563402d8f1", "c6ae15ec89da", "c6bc20f1d6ba", "c6ed855bfc9a", "c6fba8d02cf5", "c7150bc9cdbf", "c77a5f306917", "c806c2359320", "c814415c3fd2", "c8eb6d8a0916", "c91fafed7276", "c984b0818fd7", "c989b2026ed1", "c9acc7a702d0", "c9fd72f99889", "c9fed203f285", "ca136fce936f", "ca49dc0856ca", "ca606acbf6de", "ca84830040bb", "ca98973497d2", "caee23ced866", "cb447cee2d38", "cb4d53fd1198", "cb864247516e", "cbbeed87e86f", "cc314c088006", "cc5ffb076875", "ccbeb5cd7e08", "ccc0122edf2b", "ccec9e90bcbe", "ce13550164bd", "ce2b908ca32f", "ce43814e729b", "ce88be0375e4", "cf2f4626d0ed", "cf3402cae21b", "cfccd4971eaa", "d05aa4fd20ef", "d0c04a655001", "d0d2a70a7664", "d1499a2e70be", "d15575c812ca", "d1d856edb2b4", "d254e390713f", "d2564ddecdb4", "d28693ddb64b", "d3541a4b8ed8", "d3945dad92f0", "d4266bd03660", "d4a97afac6a9", "d4d63ea9f858", "d50e7627c419", "d5593320a9ef", "d55bdeb9cbc7", "d57aaaaa9b0e", "d5ca413f8b2b", "d628cdf33da0", "d63410e53db0", "d696238980c7", "d6b5a91043da", "d6c9c166ac59", "d6f418143bc0", "d6faf6321086", "d70a45b224f6", "d77daab8c89e", "d7d203bee40b", "d865c3d2cbde", "d88d9564b697", "d8d8b7ec2362", "d8ffc7f3ab42", "d9f053e5c7da", "da009b83a5a9", "da0c150ce8c4", "da516fc381a9", "daac95e3ab96", "db794d4aece9", "db874dae3056", "dbdfc36b289f", "dc0119372b91", "dc288a4ea4a4", "dc3dde570034", "dc458d7e5c95", "dc8a41e465d5", "dce370315c55", "dce8a8107bcb", "dd1287b26649", "dda20d913403", "dee86756b590", "df070b961e03", "df08814c63ca", "df1593e19c6d", "df904d7eecd8", "dfcb8d4a740a", "e0082c9d52e0", "e00de085346a", "e04e402d511c", "e05887d7fe5f", "e120ff3366b5", "e1bfb786d3ea", "e1cbbd94eac1", "e21957ba686c", "e234eecef3b0", "e286a0b2af99", "e2b253063103", "e2bb5d3ec823", "e2f129688f03", "e3744b9c3904", "e3916dfd0211", "e3a8578029b8", "e3ac4e76d5a3", "e40e3c3ca69b", "e599c0b5f5f1", "e59b9d1c1782", "e5a4a230b0cd", "e5a56c5429c7", "e61e8ea9f601", "e6834c3cd6db", "e6f185340229", "e6fcdab1a4a4", "e74c9aad7c5d", "e7580b2c8558", "e782232be061", "e7a6dd3bdce0", "e7fb6b1b065d", "e801386c46db", "e82c74dc9001", "e84f466518ff", "e8b514dd0e36", "e8d2504afc5c", "e9211dd63fe7", "e9326dc81a5f", "e9c0a461e3d3", "e9ff3857c324", "ead512ab8605", "eb0e02dfd8b4", "eb31dd23a4d1", "ebb92a139ff7", "ebded657bc25", "ebe50a83c734", "ebf22557e0ee", "ec15f2cdaa59", "ec1cc7b5add6", "ec8955c4d497", "ecbdee773f9c", "ed36dcd35ce6", "ed44623869f0", "edb7bf040522", "edd5c21db1a3", "ee0dc7b31eac", "ee8a2d661d7f", "eedce5235b89", "ef4d9cb1aa8f", "efa210449ed9", "f0476f627a5b", "f05fd86bb630", "f066cae0e608", "f0fec6909507", "f15e47914a79", "f1999f03a6db", "f2a8a13e4253", "f2ccf03ec33a", "f3157aaad444", "f35410f5baf2", "f39ebfe4f0c8", "f3a4f8c24466", "f3b8d6e26800", "f3f99de4688b", "f4001865de58", "f48ffe25d2d2", "f4b956d2fb7d", "f4f05bc6723a", "f595d3bc2328", "f603db16b0b0", "f627f69a741d", "f6a03d6833d5", "f77b29258760", "f7a3cc682147", "f7fa6c0182b8", "f8168e96c47f", "f828460ac473", "f863bcbe5a29", "f87fbd5452e6", "f8be469c9a00", "f8ed78aa6b0b", "f8fe087cdee6", "f9267f797d9f", "f9487d76af35", "f95cb0064353", "f96699275b1f", "f97daadafe5d", "f9be3fe7fe12", "f9c69253eb96", "f9db21f97f38", "fa1dc2617e96", "fa45822c598d", "fabe1f706a06", "fb385cdac722", "fb6fc5634d10", "fb8eeb053e63", "fba4db3292c2", "fbcffcbc4280", "fbea4a31e7a0", "fbf8b7917265", "fc2dfa9082ee", "fc5796e84f88", "fca21b899581", "fce9e0ff9c35", "fcf958ea694f", "fd28a2f58969", "fd466d4ee50a", "fd6afe9f9dae", "fd98b11a8ea6", "fdbcf0cc0cfb", "fdce0232cf8f", "feaf3d71245b", "ffeb7ecdc58a"]
H11_TOKCFG = "{\n  \"add_bos_token\": false,\n  \"add_prefix_space\": false,\n  \"added_tokens_decoder\": {\n    \"151643\": {\n      \"content\": \"<|endoftext|>\",\n      \"lstrip\": false,\n      \"normalized\": false,\n      \"rstrip\": false,\n      \"single_word\": false,\n      \"special\": true\n    },\n    \"151644\": {\n      \"content\": \"<|im_start|>\",\n      \"lstrip\": false,\n      \"normalized\": false,\n      \"rstrip\": false,\n      \"single_word\": false,\n      \"special\": true\n    },\n    \"151645\": {\n      \"content\": \"<|im_end|>\",\n      \"lstrip\": false,\n      \"normalized\": false,\n      \"rstrip\": false,\n      \"single_word\": false,\n      \"special\": true\n    },\n    \"151646\": {\n      \"content\": \"<|object_ref_start|>\",\n      \"lstrip\": false,\n      \"normalized\": false,\n      \"rstrip\": false,\n      \"single_word\": false,\n      \"special\": true\n    },\n    \"151647\": {\n      \"content\": \"<|object_ref_end|>\",\n      \"lstrip\": false,\n      \"normalized\": false,\n      \"rstrip\": false,\n      \"single_word\": false,\n      \"special\": true\n    },\n    \"151648\": {\n      \"content\": \"<|box_start|>\",\n      \"lstrip\": false,\n      \"normalized\": false,\n      \"rstrip\": false,\n      \"single_word\": false,\n      \"special\": true\n    },\n    \"151649\": {\n      \"content\": \"<|box_end|>\",\n      \"lstrip\": false,\n      \"normalized\": false,\n      \"rstrip\": false,\n      \"single_word\": false,\n      \"special\": true\n    },\n    \"151650\": {\n      \"content\": \"<|quad_start|>\",\n      \"lstrip\": false,\n      \"normalized\": false,\n      \"rstrip\": false,\n      \"single_word\": false,\n      \"special\": true\n    },\n    \"151651\": {\n      \"content\": \"<|quad_end|>\",\n      \"lstrip\": false,\n      \"normalized\": false,\n      \"rstrip\": false,\n      \"single_word\": false,\n      \"special\": true\n    },\n    \"151652\": {\n      \"content\": \"<|vision_start|>\",\n      \"lstrip\": false,\n      \"normalized\": false,\n      \"rstrip\": false,\n      \"single_word\": false,\n      \"special\": true\n    },\n    \"151653\": {\n      \"content\": \"<|vision_end|>\",\n      \"lstrip\": false,\n      \"normalized\": false,\n      \"rstrip\": false,\n      \"single_word\": false,\n      \"special\": true\n    },\n    \"151654\": {\n      \"content\": \"<|vision_pad|>\",\n      \"lstrip\": false,\n      \"normalized\": false,\n      \"rstrip\": false,\n      \"single_word\": false,\n      \"special\": true\n    },\n    \"151655\": {\n      \"content\": \"<|image_pad|>\",\n      \"lstrip\": false,\n      \"normalized\": false,\n      \"rstrip\": false,\n      \"single_word\": false,\n      \"special\": true\n    },\n    \"151656\": {\n      \"content\": \"<|video_pad|>\",\n      \"lstrip\": false,\n      \"normalized\": false,\n      \"rstrip\": false,\n      \"single_word\": false,\n      \"special\": true\n    },\n    \"151657\": {\n      \"content\": \"<tool_call>\",\n      \"lstrip\": false,\n      \"normalized\": false,\n      \"rstrip\": false,\n      \"single_word\": false,\n      \"special\": false\n    },\n    \"151658\": {\n      \"content\": \"</tool_call>\",\n      \"lstrip\": false,\n      \"normalized\": false,\n      \"rstrip\": false,\n      \"single_word\": false,\n      \"special\": false\n    },\n    \"151659\": {\n      \"content\": \"<|fim_prefix|>\",\n      \"lstrip\": false,\n      \"normalized\": false,\n      \"rstrip\": false,\n      \"single_word\": false,\n      \"special\": false\n    },\n    \"151660\": {\n      \"content\": \"<|fim_middle|>\",\n      \"lstrip\": false,\n      \"normalized\": false,\n      \"rstrip\": false,\n      \"single_word\": false,\n      \"special\": false\n    },\n    \"151661\": {\n      \"content\": \"<|fim_suffix|>\",\n      \"lstrip\": false,\n      \"normalized\": false,\n      \"rstrip\": false,\n      \"single_word\": false,\n      \"special\": false\n    },\n    \"151662\": {\n      \"content\": \"<|fim_pad|>\",\n      \"lstrip\": false,\n      \"normalized\": false,\n      \"rstrip\": false,\n      \"single_word\": false,\n      \"special\": false\n    },\n    \"151663\": {\n      \"content\": \"<|repo_name|>\",\n      \"lstrip\": false,\n      \"normalized\": false,\n      \"rstrip\": false,\n      \"single_word\": false,\n      \"special\": false\n    },\n    \"151664\": {\n      \"content\": \"<|file_sep|>\",\n      \"lstrip\": false,\n      \"normalized\": false,\n      \"rstrip\": false,\n      \"single_word\": false,\n      \"special\": false\n    },\n    \"151665\": {\n      \"content\": \"<tool_response>\",\n      \"lstrip\": false,\n      \"normalized\": false,\n      \"rstrip\": false,\n      \"single_word\": false,\n      \"special\": false\n    },\n    \"151666\": {\n      \"content\": \"</tool_response>\",\n      \"lstrip\": false,\n      \"normalized\": false,\n      \"rstrip\": false,\n      \"single_word\": false,\n      \"special\": false\n    },\n    \"151667\": {\n      \"content\": \"<think>\",\n      \"lstrip\": false,\n      \"normalized\": false,\n      \"rstrip\": false,\n      \"single_word\": false,\n      \"special\": false\n    },\n    \"151668\": {\n      \"content\": \"</think>\",\n      \"lstrip\": false,\n      \"normalized\": false,\n      \"rstrip\": false,\n      \"single_word\": false,\n      \"special\": false\n    }\n  },\n  \"additional_special_tokens\": [\n    \"<|im_start|>\",\n    \"<|im_end|>\",\n    \"<|object_ref_start|>\",\n    \"<|object_ref_end|>\",\n    \"<|box_start|>\",\n    \"<|box_end|>\",\n    \"<|quad_start|>\",\n    \"<|quad_end|>\",\n    \"<|vision_start|>\",\n    \"<|vision_end|>\",\n    \"<|vision_pad|>\",\n    \"<|image_pad|>\",\n    \"<|video_pad|>\"\n  ],\n  \"bos_token\": null,\n  \"chat_template\": \"{%- if tools %}\\n    {{- '<|im_start|>system\\\\n' }}\\n    {%- if messages[0].role == 'system' %}\\n        {{- messages[0].content + '\\\\n\\\\n' }}\\n    {%- endif %}\\n    {{- \\\"# Tools\\\\n\\\\nYou may call one or more functions to assist with the user query.\\\\n\\\\nYou are provided with function signatures within <tools></tools> XML tags:\\\\n<tools>\\\" }}\\n    {%- for tool in tools %}\\n        {{- \\\"\\\\n\\\" }}\\n        {{- tool | tojson }}\\n    {%- endfor %}\\n    {{- \\\"\\\\n</tools>\\\\n\\\\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\\\\n<tool_call>\\\\n{\\\\\\\"name\\\\\\\": <function-name>, \\\\\\\"arguments\\\\\\\": <args-json-object>}\\\\n</tool_call><|im_end|>\\\\n\\\" }}\\n{%- else %}\\n    {%- if messages[0].role == 'system' %}\\n        {{- '<|im_start|>system\\\\n' + messages[0].content + '<|im_end|>\\\\n' }}\\n    {%- endif %}\\n{%- endif %}\\n{%- set ns = namespace(multi_step_tool=true, last_query_index=messages|length - 1) %}\\n{%- for message in messages[::-1] %}\\n    {%- set index = (messages|length - 1) - loop.index0 %}\\n    {%- if ns.multi_step_tool and message.role == \\\"user\\\" and not(message.content.startswith('<tool_response>') and message.content.endswith('</tool_response>')) %}\\n        {%- set ns.multi_step_tool = false %}\\n        {%- set ns.last_query_index = index %}\\n    {%- endif %}\\n{%- endfor %}\\n{%- for message in messages %}\\n    {%- if (message.role == \\\"user\\\") or (message.role == \\\"system\\\" and not loop.first) %}\\n        {{- '<|im_start|>' + message.role + '\\\\n' + message.content + '<|im_end|>' + '\\\\n' }}\\n    {%- elif message.role == \\\"assistant\\\" %}\\n        {%- set content = message.content %}\\n        {%- set reasoning_content = '' %}\\n        {%- if message.reasoning_content is defined and message.reasoning_content is not none %}\\n            {%- set reasoning_content = message.reasoning_content %}\\n        {%- else %}\\n            {%- if '</think>' in message.content %}\\n                {%- set content = message.content.split('</think>')[-1].lstrip('\\\\n') %}\\n                {%- set reasoning_content = message.content.split('</think>')[0].rstrip('\\\\n').split('<think>')[-1].lstrip('\\\\n') %}\\n            {%- endif %}\\n        {%- endif %}\\n        {%- if loop.index0 > ns.last_query_index %}\\n            {%- if loop.last or (not loop.last and reasoning_content) %}\\n                {{- '<|im_start|>' + message.role + '\\\\n<think>\\\\n' + reasoning_content.strip('\\\\n') + '\\\\n</think>\\\\n\\\\n' + content.lstrip('\\\\n') }}\\n            {%- else %}\\n                {{- '<|im_start|>' + message.role + '\\\\n' + content }}\\n            {%- endif %}\\n        {%- else %}\\n            {{- '<|im_start|>' + message.role + '\\\\n' + content }}\\n        {%- endif %}\\n        {%- if message.tool_calls %}\\n            {%- for tool_call in message.tool_calls %}\\n                {%- if (loop.first and content) or (not loop.first) %}\\n                    {{- '\\\\n' }}\\n                {%- endif %}\\n                {%- if tool_call.function %}\\n                    {%- set tool_call = tool_call.function %}\\n                {%- endif %}\\n                {{- '<tool_call>\\\\n{\\\"name\\\": \\\"' }}\\n                {{- tool_call.name }}\\n                {{- '\\\", \\\"arguments\\\": ' }}\\n                {%- if tool_call.arguments is string %}\\n                    {{- tool_call.arguments }}\\n                {%- else %}\\n                    {{- tool_call.arguments | tojson }}\\n                {%- endif %}\\n                {{- '}\\\\n</tool_call>' }}\\n            {%- endfor %}\\n        {%- endif %}\\n        {{- '<|im_end|>\\\\n' }}\\n    {%- elif message.role == \\\"tool\\\" %}\\n        {%- if loop.first or (messages[loop.index0 - 1].role != \\\"tool\\\") %}\\n            {{- '<|im_start|>user' }}\\n        {%- endif %}\\n        {{- '\\\\n<tool_response>\\\\n' }}\\n        {{- message.content }}\\n        {{- '\\\\n</tool_response>' }}\\n        {%- if loop.last or (messages[loop.index0 + 1].role != \\\"tool\\\") %}\\n            {{- '<|im_end|>\\\\n' }}\\n        {%- endif %}\\n    {%- endif %}\\n{%- endfor %}\\n{%- if add_generation_prompt %}\\n    {{- '<|im_start|>assistant\\\\n' }}\\n    {%- if enable_thinking is defined and enable_thinking is false %}\\n        {{- '<think>\\\\n\\\\n</think>\\\\n\\\\n' }}\\n    {%- endif %}\\n{%- endif %}\",\n  \"clean_up_tokenization_spaces\": false,\n  \"eos_token\": \"<|endoftext|>\",\n  \"errors\": \"replace\",\n  \"model_max_length\": 131072,\n  \"pad_token\": \"<|endoftext|>\",\n  \"split_special_tokens\": false,\n  \"tokenizer_class\": \"Qwen2Tokenizer\",\n  \"unk_token\": null\n}"
H11_TOK_MD5 = ["bece851990c7af282c679fc345a9a821", "3b38f8a31abaad6e443b5482eb96a78b", "03cc3d53ca65cffbdd241dd1c2b42355", "558b2c6c7e5a212512558900413efb2f", "ad2768bb5ade64d8f2122150d8a8da15", "729419290dd490e57db7fba958e3bb0e", "0e872c6e959f3c8d24d4daaf5a0de54e", "ab8fedb83920518fb3ca81da0f75b7bd", "971a4c19fc668ca1993ca4cdb61bd4a9", "abf16acbf93d22e0e28490aa747010fe", "8c85fcefe4b6b3a2752ab9f5e83045cb", "a80056a34b71eabedba6ea2ea03b4f5c", "a2f9564218e9bac4c613186c00132f53", "f2bf570ab313273246cd57029e9af2a4", "1c883cb5cb4f019d1018a790f31bff22", "c217a2f155a9437f6f549e9675703a78", "ac65b4331cc8ecee11ce2b53cd292ef2", "8c01dea6b98e9b48fa3edcc338ffc20f", "49a3ba4c566006bcf7db9ac48ba9f715", "789a600f0b0c47f58d695c78c8438899", "413ccbea138dd1459cde2ebcdcc3ccdb", "7fa142d38fc82755b5d405a18a2e3518", "f46302f6f09ef8570d82fbd4eea14554", "e09a165640f21ebd34a50613eb9ad11a", "cef367286d768ca138e52053fa439a85", "fd06ad57d455a27b70c084689abade13", "3bab7f1181d5551635a10a0531e16a31", "0bdfdaa70e36360a5357400d2c26957c", "d179100732ff3adb7c703182d14aef82", "05522f014e84c3b72c7d23186f76ff42", "244141f8fa1893fed5fe3dbe9441b41d", "776b73073de8a086fa8aa19236f0ae82", "884fb43f2d1dddd75b8d1a5c355fc935", "90f68f441e6732ed32d3d7e9b3e7bc76", "de4eb11d9007b7373faa69fe4ab22cd3", "823705bb1259b6cb9d55cead6d9ba5c7", "53b6f6f9277bd63ff64a0cc0bdb21f48", "cc003a638e9bc134ffc1230d3f0644bb", "f7f792f65ea69082dce031e2d0dbffb7", "e6179609d8ca216b9ec465534b740ca9", "55c06494ac38f0ae2e008359b6d0a641", "4acaad6b0721deba9d8bb968b869c098", "2e2eeaebb9c987582c117fd775ea9fe8", "be0ef9ed6a3b403ce1ad3baaf3f5069a", "f1c2a38162f3936c836150c4872e9a8e", "1970c384041c79e07f170fca74a4a74a", "42ca5fa38507cd44187311c7c3a06a28", "400309f1418b3cf03bb2495f04e50b86", "019005253d052909c276624674ac781b", "b866988caede9bfb6ed40f54fe85fde9", "599eb042165043f530f4cc6ecc63735e", "8cdda27c5e821f09e1198ad32bd3333f", "29d2478e4e33bd00bbe3e963e74cb03a", "0e384465c295b02c854a452a0a85b94e", "a06411dd801fc52d97f6585034154fc1", "360c508759c54eae5b51320aa8a017ef", "d3fd8e8c5d2cbdadc9b13cbae0e857da", "df2f0ef6427aec3e006f39db08234f18", "71bd98b21b45dcc1a778f04d6558f3c8", "dfbeb785a1c0dcc8fc9f5f47f8a84ecc", "986992d323706cd679fe9fc7e6a9accc", "dd808d4add180b1dd0f1683fe6546a72", "b06ff0f6ad974e270ea3c965281d587c", "ddcff5ee923d20051bed37591dc1cb12", "ae8641ea7bd91f84db7e94174cc789be", "dd1ae328e4750d94e85c5051f5ad3002", "cdab62f8c4c60fbea4a7a440cc99660a", "491aeaa4e263efd3f0b38eaaf30a8d28", "e9de37e82097e472ec1d67f90e476a12", "ab3760a03b4d4c0040bbaef87725decb", "eb868d474ba11d874b14438c37325f39", "b94812edb9cd422b5fc09bd099ae9dde", "49ce4d59d902012b0e106d26c00b8f76", "91b10b372fce20c1b44a44eb90f310f3", "efe96e8ac542f786160fd0547e7c111f", "52e877082d4f7bdf17b7fc4b3077d7fc", "b0c09cfe51eeb4b35d4e36cf82175ec5", "782139f5dce77257023be0626355a11e", "9b47c7fd6109f52520ac5d5818f589c9", "1e295d4af267ab3a39df96e4ce9cb7ac", "39809d0d18aa476cbc416726b94b414e", "8ccdec6b57e912edde5a7d9106b84d89", "1c25ca66fafc7a9ea1d27782e8957ddd", "5d9528e2046d2a609695b7e7110ab040", "5df5c925b12a548698ac9c4ed978ee0e", "828291fed72716541eb5c0c2c9b1cd10", "9532b1cb535f330500889264cccdbff7", "fec8782c6ad907508964c62a2d7fe1b8", "a7199ec9c3a6874f4bbd249facf04e72", "f14cc16c23336997c6b5225471151bde", "5f7b128b6182b7fc2a4d5e5bf457db53", "4aca950cc9f780d425a6f908c2e76a87", "1aab0cdf85fbf92cf442955b61da5532", "2ee81a660650f65ebbbc323966258de9", "e0ac9d362dbfd62f8717b61fb2a89e0f", "642c9d36fb6a18b66727b271f484dbd1", "69d29eb5ad2bba215170bf52c7cdd7ef", "2e490c22db041a7affca4206e14c95df", "62827a9b669ff326eeae319bc38a1d6f", "821b3438db436f72a6ff8090a1836441", "be892343eaf68550c157d15a9633170a", "59e27c01d491bd257d12b676a6fe6fb4", "97dec4c0fe37644d3d5759d3579ce0b5", "0d1e28796c1ad61cc1c46994bca06b6b", "8cf8fa8c367d31e8f3c86f22462573ea", "8ad9876e7f6c163c99714781be8d0034", "d8f7d849cd66b393cc3d1118c7ddb3f1", "0f297c38809db81497b0854a994473a1", "407264c189176ebc9d7a60e4b61d6873", "0a75144a6692f3a834606eb3eb49eb1c", "325197a7186a91436ac579fe7787772e", "1dff407e39cd2f5f88ec7b963a5845c0", "28790bf313f3de29a39dc2dde71d8449", "f68fd339c4c049ac7f7a29f9a78e1ee2", "6d0bfad6fd11c624f6907c96474a07ce", "94a49c1bdb9629342dcbcb9c547ee281", "0f85d41220b7204c39f88159bd7a5740", "2e1de509886625c41e071c0166b30f78", "e7ef683bc6988acdf628f6a1792fd1cf", "a895d81a48486ed7b56f845310380570", "2cacf34d36a42f4cf57c237a5234088c", "1c0d603e81f1a96f96fb152dff126621", "ecdb57cd378a22f90274fee35ef62c07", "145afde3410e591d0cb8c02061560157", "218a041d6f7d2358cb67491b994d2425", "ea26293d5f426054a93f6ff279dd1278", "3cc368099ae7942abfaff76ec97bb239", "020853f3f6ea643f8cc9754a889585ea", "98dbff105eda3aa26ffa84aa63770966", "83bfe92d4795bf5293bb074924b986cf", "f06bb1037e52e1f30b3e5645e050aaa2", "703482cd4ac8e4c032335cb06d9c05a8", "56923b927dc3e1bc948074fab7335380", "5c4f882de3dc25cec0bf5468c9ea95da", "d0e81950595b1a102ddb7d407d2116fd", "9fa0d1c4c2fad964cb905cd2304c4693", "78367193aa6cc1ca33bbfeb7ce62e47f", "1ae36d722895e19fec9db3bad6ce6271", "3aae391ee3ba9d5f6a2d02cf3423a17b", "03348121c31548404f0d189594916b3a", "de3f017a781ccf60f49a2b7bb44df5af", "c47b8141b831041396e99f07767f3464", "8926d02a0679400b3857767921fd05a3", "daa122ecb9199f24cb3d6deffa4999fa", "f9e1b6be36759e9342763e505b3c0017", "079be465d115547b499441213c1110f9", "b83bfce3c5307bcf344deb6940fdfa45", "90b234a664e987b2b8892d6dbdab658a", "3e58cba4389c62d7da8b12878cb22a42", "bf22e6eb2f05cae9b1651a2e1ad50011", "4ab2f0a4fb262006f0be39d5e5a21c0b", "c7bf41138818249b7ff979639c7792f9", "0d471558aa3f4fd4074a4a99fcf43a82", "e6efe7108269ed28a7f0521089b004f1", "75d162e49ab1ed28f22866983858c4dd", "0098c65cd2b1ce62fa7dbf917be49fb4", "554ad17f14800d40af8c46d154ca630d", "e95252c23521b1bc015e7e9d3197ddf6", "0f7b88e923b7f3b7f8fdfd1fa7acef0c", "4de365cdb1352a10f38579449d8afd34", "8d39bf787a1bda75af824eee76227d1f", "9caa038ac58b4779f55775d07a9f455b", "1479e56b9a426f294aa04475b0956c70", "882028adad61d95d101b37c3f4464241", "1f9bf766f0b552fbf7514f1ce77f4ff0", "047211746cd8379a36c7e591cb12a0ef", "ff5020915e468392fb8fbe63a8a4e316", "c4453211f4109c2b677b5bd1447cd25e", "7c829d21cbd2807ad18dffdda7375526", "cc818400f974d1764c37bf45891b8ea7", "dab00d9eacc7c07650dbde6101123eb6", "89b315771fcbc9054846f2871e8ead03", "3ce12c586207909213a463d4f05314e9", "c4a8fda723febaec0ff6ceaa8b792c22", "f44644b83e716e7fc42c8f40d6a6224d", "a3c7487a2fae891b825dafb8fad1edf9", "457302eae68b0d2f1a728a483392c62f", "b6b0399955fab3023e4b1cd0ecacf377", "45e64790c3324fc0a7772379d805fc70", "8618292a7c8cac91142f25382db33b7f", "dfff9e647e6ec6b5f66aa0e12e8b42d3", "5dc47a0963f4f36bbd5370f9916c23f4", "95af25f5a6227e3d9e4c0f19a68b498a", "062f91d5df8d49ec53fbf929d72d61fd", "dcd1c2e714d165b3e7641ba7cc558620", "6d981b44ab6b505c9c56bfdc64b75a91", "02833d4117cfdbe888cb3cc270b79a67", "f9a96b5262545a3b61df2db7a0ced11d", "923937ae781b2a6bbee0b5318ad5e6d7", "a8086de8fc6895c565141500eb1eff7d", "1ade2ba6827e0da87e8d993d8ab8b931", "58589f635cb8cf92497aa2ef661c384e", "d92f7524e105942b4d79e1fea8eaec54", "44b7d6088386b6b76f0ea7f0dcc0c3a2", "537b1ba3676fe88e72cacafd4529d546", "a1a412820d67757157ace66687c0fc95", "047cc788630f5aca68d9d55aa1b65bf4", "a28d69e6b0322eadb64015bc9e7ba94f", "1802a96c6da2573f80b66f8f7b0dda9b", "50b91697d8d16c1cef0213e1d97345d1"]
H11_TOK_REF = "서버 transformers 5.24.1, out/v15/H9/smoke/tok8b (tokenizer.json 3f99a313, tokenizer_config.json 5a655ca7), fold 0 앞 200행"

"""v16-H2 측정 (design.md): Qwen3-14B-Base 앞 27층(L27A, H11 구조) + seed 42 무작위 LoRA·머리로 T4 두 장 추론을 잽니다. 학습·제출 없음.
판: F fp16 두 장 나누기 / N nf4-fp16 한 장에 하나(두 장 동시) / B nf4-bf16 한 장(F·N 모두 넘칠 때만). F2는 2차에서 안 잼(design.md 10.2).
2차(design.md 10장): 긴 배치 토큰 예산 쪼갬, F를 함수 안에서 재고 내린 뒤 장별 alloc 확인, 토크나이저 200행 대조.
잴 값: (a) 장별 최대 메모리 (b) 초/행·fold 모델 (c) 은닉 상태 28개(임베딩 출력 + 27층)의 NaN·inf 수와 최대 |h| (d) N의 같은 값.
커널 셀은 F0_IDS·OTHER_IDS를 정의한 뒤 이 파일 내용을 그대로 실행합니다. CPU smoke는 H2_CPU=1(작은 모델, 장치 "cpu" 둘).
"""
import gc, glob, hashlib, json, math, os, subprocess, sys, threading, time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pandas as pd

T_START = float(os.environ.get("H2_T_START") or time.time())
CPU = os.environ.get("H2_CPU") == "1"
IN = Path(os.environ.get("NTL_INPUT", "/kaggle/input"))
OUT = Path(os.environ.get("H2_OUT", "/kaggle/working"))
OUT.mkdir(parents=True, exist_ok=True)
TIME_RULE_H = float(os.environ.get("H2_TIME_RULE_H", "2.5"))  # design.md 6장
SMOKE_INF = os.environ.get("H2_SMOKE_INF") == "1"  # CPU smoke: 층 5 출력에 inf를 넣어 (c)가 잡는지 봄
SMOKE_ROWS = int(os.environ.get("H2_SMOKE_ROWS", "0"))  # CPU smoke: 앞 이만큼 행만 추론(행 고르기는 1,540 그대로 점검)
LOG = open(OUT / "h2.log", "a")


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.write(s + "\n")
    LOG.flush()


def el_h():
    return (time.time() - T_START) / 3600


CFG = dict(keep_layers=27, depths=[2, 4, 6, 8, 12, 16, 20, 27], lora_targets=("q_proj", "k_proj", "v_proj", "o_proj"), lora_r=16, lora_alpha=32,
           max_len=384, bos_id=151643, pad_id=151643, echo_sep="\n\n", predict_batch_size=16, K=18, seed=42,
           lora_a_std=0.0225, lora_b_std=0.0188,  # design.md 3장: 우리 H3m s42 fold 0 어댑터의 A·B 표준편차 중앙값 0.02246·0.01881
           split_last_gpu0=12,  # F: 층 0~12는 GPU 0, 13~26은 GPU 1
           max_s_per_row_fold=0.6, budget_14b_h=5.2, base_kernel_h={6000: 2.8, 4000: 2.1}, rows_hidden=(6000, 4000),
           b_rows=160, f2_rows=540,
           tok_budget=int(os.environ.get("H2_TOK_BUDGET", "10240")),  # design.md 10.1: 배치 폭 x 행 수 > 16 x 640이면 8행으로 쪼갬 (smoke만 env로 작게)
           probes=((8, 768), (16, 640), (16, 384)), probes_rule=((8, 768), (16, 640)), alloc_soft_gib=13.5, free_tol_gib=0.1, tok_rows=200)
EXPECT = dict(n_lora=108, trainable=14974994, n_linear4bit=27 * 7, hidden=5120, layers_orig=40)
SHA = {  # H11 colab/vm_get_base.py = analysis_v15/H6_qwen14b/design.md 2.1절 (HF Qwen/Qwen3-14B-Base revision 0b0bd373)
    "model-00001-of-00008.safetensors": "fd1c6d2cf56f0a67d4d1491e8fee36cc6e5bfd6a114ab4e61667a63763662b3a",
    "model-00002-of-00008.safetensors": "92dbde5d38ecb4fb25b405d1c4d46907481317be6646e8492a22463b48fd09a5",
    "model-00003-of-00008.safetensors": "60945918edc6fb2eca950ca2d6d350020f31b805d02b7cac53cd1fac96c1a804",
    "model-00004-of-00008.safetensors": "dc3757a85266e177e57719b334052137d881f4d5a586a4a239c5844c00f9fbb5",
    "model-00005-of-00008.safetensors": "10d1be9a383fd3371f00916d26484a263c08649bfc59ba94a7afe78ae86285ce",
    "model-00006-of-00008.safetensors": "c046e2c218ad550b8a535ce001b258913c5d956e243d01c2a67acc8c4bca8294",
    "model-00007-of-00008.safetensors": "27a80e8c324120762187ae76b8cb4983e332b6843645d79137cefe964b19ed2a",
    "model-00008-of-00008.safetensors": "73bcc7f129c1884540a8ea079cd5e8b3ec07f4cd66bf1b5a71d3d2c276af160f",
}
MD5 = {"config.json": "9a3272cf83c518f1cc588455979ec570", "model.safetensors.index.json": "00e27550cbdb95dee362d8c12e3d333a",
       "tokenizer.json": "3f99a313c3754208a7f3acfccadc53cd", "tokenizer_config.json": "5a655ca7878bcd7dd398020de8f7df9b",
       "vocab.json": "613b8e4a622c4a2c90e9e1245fc540d6", "merges.txt": "72dacf1de43bc354dc3c521e44ed0b24"}
WHEEL_MD5 = "7b70f79244bb1624ebb12936b760d54e"
TRAIN_MD5 = "61f581c1bdd4664d588a7c23c413ba0a"
RES = dict(design="analysis_v16/H2_14b_infer_t4/design.md", cfg={k: (list(v) if isinstance(v, tuple) else v) for k, v in CFG.items() if k != "base_kernel_h"},
           phases={}, notes=[])
STATS = {}  # npz로 저장 (판별 층 통계·로짓)


def save():
    RES["elapsed_h"] = round(el_h(), 4)
    json.dump(RES, open(OUT / "h2_result.json", "w"), ensure_ascii=False, indent=1, default=str)
    if STATS:
        np.savez_compressed(OUT / "h2_stats.npz", **STATS)


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def one(pattern):
    hits = sorted(glob.glob(str(pattern), recursive=True))
    return hits[0] if hits else None


say(f"== H2 START == {time.strftime('%F %T')} | CPU 모드 {CPU} | 시간 규칙 {TIME_RULE_H}시간")

# ---- 1. 환경·입력 ----
import torch
from torch import nn

if not CPU:
    whl = one(IN / "**/bitsandbytes-0.50.2-*.whl")
    try:
        assert whl and md5(whl) == WHEEL_MD5, f"wheel 없음 또는 md5 다름: {whl}"
        r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--no-index", whl], capture_output=True, text=True)
        assert r.returncode == 0, (r.stdout + r.stderr)[-300:]
        import bitsandbytes  # noqa: F401
        RES["bitsandbytes"] = bitsandbytes.__version__
    except Exception as e:  # N·B만 못 잼
        RES["bitsandbytes"] = f"설치 실패: {type(e).__name__}: {str(e)[:200]}"
import transformers
from transformers import AutoConfig, AutoModel, AutoTokenizer

transformers.logging.set_verbosity_error()
NG = 0 if CPU else torch.cuda.device_count()
RES["env"] = dict(torch=torch.__version__, transformers=transformers.__version__, python=sys.version.split()[0], n_gpu=NG,
                  gpus=[torch.cuda.get_device_name(i) for i in range(NG)],
                  gpu_total_gib=[round(torch.cuda.get_device_properties(i).total_memory / 2**30, 3) for i in range(NG)])
say(f"환경 {RES['env']} | bitsandbytes {RES.get('bitsandbytes')}")
if not CPU:
    assert NG >= 2, "T4 두 장이 아닙니다"
DEVS = ["cpu", "cpu"] if CPU else [torch.device("cuda:0"), torch.device("cuda:1")]

BASE = os.environ.get("H2_BASE") or (os.path.dirname(one(IN / "**/14b-base/**/model-00001-of-00008.safetensors") or "") or None)
assert BASE and os.path.exists(f"{BASE}/config.json"), f"14B 몸통 폴더를 못 찾음: {BASE}"
COMP = os.environ.get("H2_COMP") or os.path.dirname(one(IN / "**/name-that-llm/**/train.csv") or one(IN / "**/train.csv"))
say(f"몸통 {BASE} | 대회 데이터 {COMP}")

# ---- 2. sha256·md5 대조 (기록만, design.md 2장) ----
t = time.time()
sha = {}
procs = {n: subprocess.Popen(["sha256sum", f"{BASE}/{n}"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
         for n in SHA if os.path.exists(f"{BASE}/{n}")}
for n, want in SHA.items():
    got = procs[n].communicate()[0].split()[0] if n in procs else None
    sha[n] = dict(got=got, same=got == want)
for n, want in MD5.items():
    got = md5(f"{BASE}/{n}") if os.path.exists(f"{BASE}/{n}") else None
    sha[n] = dict(got=got, same=got == want)
RES["sha"] = dict(files=sha, all_same=all(v["same"] for v in sha.values()), seconds=round(time.time() - t, 1),
                  ref="HF Qwen/Qwen3-14B-Base revision 0b0bd3732e2c374d483664439ea334928b65f304 (H11 vm_get_base.py)")
say(f"sha256 8개 + md5 6개 대조: 모두 같음 {RES['sha']['all_same']} | 다른 파일 {[n for n, v in sha.items() if not v['same']]} | {RES['sha']['seconds']}초")
save()

# ---- 3. 행 (design.md 4장) ----
train = pd.read_csv(f"{COMP}/train.csv")
RES["train_md5_same"] = md5(f"{COMP}/train.csv") == TRAIN_MD5
pos = {s: i for i, s in enumerate(train.id.astype(str))}
ROWS = [pos[s] for s in F0_IDS] + [pos[s] for s in OTHER_IDS]  # noqa: F821 (커널 셀이 정의)
assert len(ROWS) == 1540 and len(set(ROWS)) == 1540 and len(F0_IDS) == 540  # noqa: F821
if SMOKE_ROWS:
    ROWS = ROWS[:SMOKE_ROWS]
TEXTS = train.text.astype(str).values[ROWS].tolist()
NF0 = min(540, len(ROWS))
RES["rows"] = dict(n=len(ROWS), fold0=540, other=1000, train_md5_same=RES["train_md5_same"], smoke_rows=SMOKE_ROWS)
say(f"행 {len(ROWS)}개 (fold 0 540 + fold 1~4 seed 0 1,000) | train.csv md5 같음 {RES['train_md5_same']}")


# ---- 4. 모델 (H11 train_h11_run.py 구조, 학습 함수 없음) ----
class LoRALinear(nn.Module):  # H11 그대로
    def __init__(self, base, r, alpha, dropout):
        super().__init__()
        self.base = base
        dv = base.weight.device
        self.A = nn.Linear(base.in_features, r, bias=False, device=dv, dtype=torch.float32)
        self.B = nn.Linear(r, base.out_features, bias=False, device=dv, dtype=torch.float32)
        nn.init.kaiming_uniform_(self.A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.B.weight)
        self.scale = alpha / r
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        delta = self.B(self.A(self.drop(x.to(self.A.weight.dtype))))
        return self.base(x) + (delta * self.scale).to(x.dtype)


def add_lora(trunk):
    for p in trunk.parameters():
        p.requires_grad_(False)
    n = 0
    for module in list(trunk.modules()):
        for name, child in list(module.named_children()):
            if name in CFG["lora_targets"] and isinstance(child, nn.Linear):
                setattr(module, name, LoRALinear(child, CFG["lora_r"], CFG["lora_alpha"], 0.05))
                n += 1
    return n


class StyleClassifier(nn.Module):
    """H11 StyleClassifier와 같은 계산. 다른 점: 은닉 상태·풀링 마스크가 장치 여러 개에 있을 수 있어 깊이마다 장치를 맞추고, 은닉 상태를 돌려줄 수 있음."""

    def __init__(self, trunk, depths, n_classes, amp_dtype):
        super().__init__()
        self.trunk, self.depths, self.amp_dtype = trunk, depths, amp_dtype
        hidden = trunk.config.hidden_size
        self.norms = nn.ModuleList(nn.LayerNorm(hidden) for _ in depths)
        self.drop = nn.Dropout(0.1)
        self.head = nn.Linear(hidden * len(depths), n_classes)

    def forward(self, input_ids, attention_mask, pool_mask, want_hs=False):
        ctx = torch.autocast("cuda", dtype=self.amp_dtype) if self.amp_dtype is not None else nullcontext()
        with ctx:
            out = self.trunk(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True, use_cache=False)
        hs = out.hidden_states
        dev = self.head.weight.device
        feats = []
        for depth, norm in zip(self.depths, self.norms):
            h = hs[depth]
            m = pool_mask.to(h.device).unsqueeze(-1).float()
            pooled = (h.float() * m).sum(1) / m.sum(1).clamp(min=1)
            feats.append(norm(pooled.to(dev)))
        logits = self.head(self.drop(torch.cat(feats, dim=-1)))
        return (logits, hs) if want_hs else logits


def random_state(model):
    """design.md 3장: LoRA A ~ N(0, 0.0225), B ~ N(0, 0.0188), 이름순·seed 42(CPU 생성기). LayerNorm·머리는 seed 42 nn 기본 초기값.
    두 판(F·N)에 같은 값이 얹히도록 CPU에서 만들고 이름으로 복사."""
    g = torch.Generator().manual_seed(CFG["seed"])
    st = {}
    for n, p in sorted(model.named_parameters()):
        if n.endswith(".A.weight"):
            st[n] = torch.randn(p.shape, generator=g) * CFG["lora_a_std"]
        elif n.endswith(".B.weight"):
            st[n] = torch.randn(p.shape, generator=g) * CFG["lora_b_std"]
    torch.manual_seed(CFG["seed"])
    hidden = model.trunk.config.hidden_size
    norms = nn.ModuleList(nn.LayerNorm(hidden) for _ in model.depths)
    head = nn.Linear(hidden * len(model.depths), CFG["K"])
    st.update({f"norms.{k}": v for k, v in norms.state_dict().items()})
    st.update({f"head.{k}": v for k, v in head.state_dict().items()})
    return st


RAND = {}


def apply_random(model):
    if not RAND:
        RAND.update(random_state(model))
        a = [v.std().item() for k, v in RAND.items() if k.endswith(".A.weight")]
        b = [v.std().item() for k, v in RAND.items() if k.endswith(".B.weight")]
        RES["random_init"] = dict(n_A=len(a), n_B=len(b), A_std_median=float(np.median(a)), B_std_median=float(np.median(b)),
                                  head_w_md5=hashlib.md5(RAND["head.weight"].numpy().tobytes()).hexdigest())
        say(f"무작위 LoRA·머리 (seed 42): {RES['random_init']}")
    params = dict(model.named_parameters())
    with torch.no_grad():
        for k, v in RAND.items():
            params[k].data.copy_(v.to(params[k].device, params[k].dtype))
    assert set(RAND) == {n for n, p in model.named_parameters() if p.requires_grad} | {n for n in RAND if n.startswith(("norms.", "head."))}


def trunk_config():
    cfg = AutoConfig.from_pretrained(BASE)
    n_orig = cfg.num_hidden_layers
    cfg.num_hidden_layers = CFG["keep_layers"]
    if getattr(cfg, "layer_types", None):
        cfg.layer_types = cfg.layer_types[:CFG["keep_layers"]]
    return cfg, n_orig


def split_device_map(cfg):
    """F: 층 0~12 → GPU 0, 13~26 → GPU 1, 그 밖 최상위 모듈(임베딩·rotary)은 GPU 0, norm은 GPU 1. 이름은 meta 모델에서 읽음."""
    with torch.device("meta"):
        m = AutoModel.from_config(cfg)
    names = [n for n, _ in m.named_children()]
    d0, d1 = (DEVS[0], DEVS[1]) if CPU else (0, 1)
    dm = {}
    for n in names:
        if n == "layers":
            dm.update({f"layers.{i}": (d0 if i <= CFG["split_last_gpu0"] else d1) for i in range(len(m.layers))})
        else:
            dm[n] = d1 if n == "norm" else d0
    del m
    return dm


def build(mode, gpu=None):
    """mode: F(fp16 두 장 나누기, CPU smoke는 fp32) / N(nf4-fp16, GPU gpu 한 장) / B(nf4-bf16, GPU gpu 한 장)."""
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(BASE, padding_side="right")
    assert tok.convert_ids_to_tokens(CFG["bos_id"]) == "<|endoftext|>" and tok.pad_token_id == CFG["pad_id"]
    cfg, n_orig = trunk_config()
    kw = dict(config=cfg, attn_implementation="sdpa", output_loading_info=True)
    if mode == "F":
        amp = None if CPU else torch.float16
        dm = split_device_map(cfg)
        kw.update(dtype=torch.float32 if CPU else torch.float16)
        if not CPU:  # CPU smoke는 accelerate가 없어 나누기 표(dm)만 만들고 기록함
            kw.update(device_map=dm)
        head_dev = DEVS[1]
    else:
        from transformers import BitsAndBytesConfig
        amp = torch.float16 if mode == "N" else torch.bfloat16
        kw.update(quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                                         bnb_4bit_compute_dtype=amp), dtype=amp, device_map={"": gpu})
        dm = {"": gpu}
        head_dev = DEVS[gpu]
    trunk, linfo = AutoModel.from_pretrained(BASE, **kw)
    t1 = time.time()
    trunk.norm = nn.Identity()
    n_lora = add_lora(trunk)
    depths = [d for d in CFG["depths"] if d <= len(trunk.layers)]
    model = StyleClassifier(trunk, depths, CFG["K"], amp)
    model.norms.to(head_dev)
    model.head.to(head_dev)
    model.eval()
    apply_random(model)
    n4 = 0
    if mode != "F":
        import bitsandbytes as bnb
        n4 = sum(1 for m in trunk.modules() if isinstance(m, bnb.nn.Linear4bit))
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    layer_dev = sorted({(i, str(next(l.parameters()).device)) for i, l in enumerate(trunk.layers)})
    left = [k for k in linfo["unexpected_keys"] if not (k.startswith("lm_head") or ("layers." in k and int(k.split("layers.")[1].split(".")[0]) >= CFG["keep_layers"]))]
    info = dict(mode=mode, gpu=gpu, n_orig=n_orig, keep=len(trunk.layers), hidden=cfg.hidden_size, n_lora=n_lora, n_linear4bit=n4, trainable=trainable,
                depths=depths, missing=len(linfo["missing_keys"]), unexpected=len(linfo["unexpected_keys"]), unexpected_kept=len(left),
                emb_dtype=str(trunk.embed_tokens.weight.dtype), emb_device=str(trunk.embed_tokens.weight.device), amp=str(amp),
                head_device=str(model.head.weight.device),
                layers_gpu0=[i for i, d in layer_dev if d in ("cuda:0",) or (CPU and i <= CFG["split_last_gpu0"])],
                layers_dev=sorted({d for _, d in layer_dev}),
                split_rule=None if mode != "F" else dict(gpu0=[i for i in range(CFG["keep_layers"]) if dm[f"layers.{i}"] in (0, DEVS[0]) and i <= CFG["split_last_gpu0"]],
                                                         gpu1=[i for i in range(CFG["keep_layers"]) if i > CFG["split_last_gpu0"]],
                                                         others={k: str(v) for k, v in dm.items() if not k.startswith("layers.")}),
                device_map_sample={k: str(v) for k, v in list(dm.items())[:3] + list(dm.items())[-3:]},
                load_s=round(t1 - t0, 1), total_s=round(time.time() - t0, 1),
                alloc_gib=None if CPU else [round(torch.cuda.memory_allocated(i) / 2**30, 3) for i in range(NG)])
    say(f"[{mode}{'' if gpu is None else gpu}] 올림: {info}")
    assert info["missing"] == 0 and not left, f"누락 키 {info['missing']}, 남긴 층의 남는 키 {left[:3]}"
    assert n_lora == EXPECT["n_lora"] and info["keep"] == CFG["keep_layers"], info
    if not CPU:
        assert trainable == EXPECT["trainable"] and cfg.hidden_size == EXPECT["hidden"] and n_orig == EXPECT["layers_orig"], info
        if mode != "F":
            assert n4 == EXPECT["n_linear4bit"], info
    return model, tok, info


# ---- 5. 토큰화·배치 (H11 tokenize_all echo 분기, make_batches 길이순, collate) ----
def tokenize(tok, texts):
    sep = tok(CFG["echo_sep"], add_special_tokens=False)["input_ids"]
    lim = CFG["max_len"] - 1
    out, starts, n_trunc = [], [], 0
    for ids in tok(texts, add_special_tokens=False)["input_ids"]:
        n_trunc += len(ids) > lim
        ids = ids[:lim] or [CFG["pad_id"]]
        out.append(np.asarray([CFG["bos_id"]] + ids + sep + ids, dtype=np.int32))
        starts.append(1 + len(ids) + len(sep))
    return out, np.array(starts), n_trunc, sep


def batches_sorted(ids_list, bs, subset=None):
    idx = np.arange(len(ids_list)) if subset is None else np.asarray(subset)
    lengths = np.array([len(ids_list[i]) for i in idx])
    order = idx[np.argsort(lengths, kind="stable")]
    return [order[i:i + bs] for i in range(0, len(order), bs)]


def batches_budget(ids_list, bs, subset=None, budget=None):
    """design.md 10.1: 길이순 bs행 배치에서 폭(가장 긴 행) x 행 수 > budget이면 반으로 계속 쪼갬. 행 집합·순서는 그대로."""
    budget = budget or CFG["tok_budget"]
    out = []
    for b in batches_sorted(ids_list, bs, subset):
        stack = [b]
        while stack:
            x = stack.pop(0)
            width = max(len(ids_list[i]) for i in x)
            if len(x) > 1 and width * len(x) > budget:
                h = (len(x) + 1) // 2
                stack[:0] = [x[:h], x[h:]]
            else:
                out.append(x)
    return out


def batch_plan(ids_list, bs, subset=None):
    bl = batches_budget(ids_list, bs, subset)
    sizes = [len(b) for b in bl]
    widths = [max(len(ids_list[i]) for i in b) for b in bl]
    return dict(budget=CFG["tok_budget"], n_batches=len(bl), by_size={str(k): sizes.count(k) for k in sorted(set(sizes))},
                max_width_full16=max([w for w, n in zip(widths, sizes) if n == bs] or [0]), max_width=max(widths),
                max_tokens_per_batch=max(w * n for w, n in zip(widths, sizes)))


def collate(ids_list, starts, idx, device):
    seqs = [ids_list[i] for i in idx]
    width = max(map(len, seqs))
    ids = torch.full((len(seqs), width), CFG["pad_id"], dtype=torch.long)
    mask = torch.zeros((len(seqs), width), dtype=torch.long)
    pool = torch.zeros((len(seqs), width), dtype=torch.long)
    for row, (i, s) in enumerate(zip(idx, seqs)):
        ids[row, :len(s)] = torch.from_numpy(s.astype(np.int64))
        mask[row, :len(s)] = 1
        pool[row, starts[i]:len(s)] = 1
    return ids.to(device), mask.to(device), pool.to(device)


def sync():
    if not CPU:
        for i in range(NG):
            torch.cuda.synchronize(i)


def reset_peaks():
    if not CPU:
        for i in range(NG):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(i)


def peaks():
    if CPU:
        return None
    return dict(alloc_gib=[round(torch.cuda.max_memory_allocated(i) / 2**30, 3) for i in range(NG)],
                reserved_gib=[round(torch.cuda.max_memory_reserved(i) / 2**30, 3) for i in range(NG)],
                free_now_gib=[round(torch.cuda.mem_get_info(i)[0] / 2**30, 3) for i in range(NG)])


class LayerStats:
    """은닉 상태마다(0 = 임베딩 출력, i = i층 출력) 패딩 아닌 토큰의 NaN 수, inf 수, 유한값 최대 |h|."""

    def __init__(self, n):
        self.nan = np.zeros(n, np.int64)
        self.inf = np.zeros(n, np.int64)
        self.maxabs = np.zeros(n, np.float64)
        self.seconds = 0.0

    def update(self, hs, attn):
        t = time.time()
        for i, h in enumerate(hs):
            v = h[attn.to(h.device).bool()]
            fin = torch.isfinite(v)
            self.nan[i] += int(torch.isnan(v).sum())
            self.inf[i] += int(torch.isinf(v).sum())
            self.maxabs[i] = max(self.maxabs[i], float(torch.where(fin, v.abs(), torch.zeros((), dtype=v.dtype, device=v.device)).max().float()))
        self.seconds += time.time() - t

    def summary(self):
        return dict(nan_total=int(self.nan.sum()), inf_total=int(self.inf.sum()), max_abs=float(self.maxabs.max()),
                    argmax_layer=int(self.maxabs.argmax()), fp16_headroom=round(65504.0 / max(self.maxabs.max(), 1e-9), 2),
                    max_abs_by_layer=[round(float(x), 2) for x in self.maxabs], nan_by_layer=self.nan.tolist(), inf_by_layer=self.inf.tolist(),
                    stats_s=round(self.seconds, 1))


INF_HOOK = []


def smoke_inf_hook(model):
    """CPU smoke 전용: 첫 배치에서 5층 출력(은닉 상태 6) 한 값에 inf를 넣음."""
    fired = []

    def hook(mod, args, out):
        if not fired:
            fired.append(1)
            h = out[0] if isinstance(out, tuple) else out
            h[0, 1, 0] = float("inf")
        return out
    INF_HOOK.append(model.trunk.layers[5].register_forward_hook(hook))


@torch.no_grad()
def run_rows(model, ids_list, starts, subset, in_dev, bs, stats=None, tag=""):
    """subset 행을 길이순 배치로 추론. 돌려줌: 로짓(len(subset) x K, subset 순서), 걸린 초(동기화 뒤), 비정상 로짓 행 수."""
    sub = np.arange(len(ids_list)) if subset is None else np.asarray(subset)
    where = {r: j for j, r in enumerate(sub)}
    out = np.zeros((len(sub), CFG["K"]), np.float32)
    sync()
    t = time.time()
    for b in batches_budget(ids_list, bs, sub):
        ids, mask, pool = collate(ids_list, starts, b, in_dev)
        if stats is None:
            logits = model(ids, mask, pool)
            out[[where[r] for r in b]] = logits.float().cpu().numpy()
        else:
            logits, hs = model(ids, mask, pool, want_hs=True)
            out[[where[r] for r in b]] = logits.float().cpu().numpy()
            stats.update(hs, mask)
            del hs
    sync()
    sec = time.time() - t
    bad = int((~np.isfinite(out).all(1)).sum())
    return out, sec, bad


@torch.no_grad()
def longest_probe(model, tok, in_dev, bs, tokens=768):
    """H3k h3k_longest_probe와 같은 가짜 배치(접두 1 + L + 구분 + L, 폭 = tokens) 3회 순전파: 장별 최대 메모리·OOM."""
    sep = tok(CFG["echo_sep"], add_special_tokens=False)["input_ids"]
    lim = min(CFG["max_len"] - 1, (tokens - 1 - len(sep)) // 2)
    width, start = 1 + lim + len(sep) + lim, 1 + lim + len(sep)
    fill = tok(" the", add_special_tokens=False)["input_ids"][0]
    r = dict(bs=bs, tokens=width, oom=False, error=None)
    reset_peaks()
    try:
        ids = torch.full((bs, width), fill, dtype=torch.long, device=in_dev)
        ids[:, 0] = CFG["bos_id"]
        mask, pool = torch.ones_like(ids), torch.zeros_like(ids)
        pool[:, start:] = 1
        ts = []
        for _ in range(3):
            sync()
            t = time.time()
            logits = model(ids, mask, pool)
            sync()
            ts.append(time.time() - t)
        r.update(s_per_batch=round(float(np.mean(ts[1:])), 3), finite=bool(torch.isfinite(logits).all()))
        del ids, mask, pool, logits
    except torch.OutOfMemoryError as e:
        r.update(oom=True, error=str(e).splitlines()[0][:200])
    gc.collect()
    r["peaks"] = peaks()
    reset_peaks()
    return r


def probe_set(model, tok, in_dev, tag):
    """design.md 10.1: 합성 배치 8x768·16x640·16x384. (a)에 드는 것은 probes_rule 둘."""
    out = []
    for bs, tokens in CFG["probes"]:
        r = longest_probe(model, tok, in_dev, bs, tokens)
        r["in_rule"] = (bs, tokens) in CFG["probes_rule"]
        pk = r.get("peaks") or {}
        r["alloc_le_soft"] = None if not pk else bool(max(pk["alloc_gib"]) <= CFG["alloc_soft_gib"])
        say(f"[{tag}] 합성 배치 {bs}x{r['tokens']}: OOM {r['oom']} | 초/배치 {r.get('s_per_batch')} | 최대 메모리 {pk or None} | alloc ≤ {CFG['alloc_soft_gib']} {r['alloc_le_soft']}"
            + (f" | {r['error']}" if r["oom"] else ""))
        out.append(r)
    return out


def alloc_now():
    return None if CPU else [round(torch.cuda.memory_allocated(i) / 2**30, 3) for i in range(NG)]


def free_model(*ms):
    for m in ms:
        del m
    gc.collect()
    if not CPU:
        torch.cuda.empty_cache()


def time_ok(name, est_h):
    if el_h() + est_h > TIME_RULE_H:
        msg = f"시간 규칙: 경과 {el_h():.2f}h + {name} 추정 {est_h:.2f}h > {TIME_RULE_H}h → {name} 안 잼"
        say(msg)
        RES["notes"].append(msg)
        RES["phases"][name] = dict(measured=False, reason="time_rule")
        save()
        return False
    return True


def measure_single(name, model, tok, info, in_dev, ids_list, starts, n_models_parallel=1):
    """F·B: 모델 하나. 합성 배치 셋 → 실제 행(배치 16 + 토큰 예산 쪼갬, OOM이면 8로 한 번 더) → (a)(b)(c)."""
    ph = dict(measured=True, load=info, oom=False)
    ph["probes"] = probe_set(model, tok, in_dev, name)
    ph["oom"] |= any(p["oom"] for p in ph["probes"] if p["in_rule"])
    ph["batching"] = batch_plan(ids_list, CFG["predict_batch_size"])
    say(f"[{name}] 배치 나눔(토큰 예산 {CFG['tok_budget']}): {ph['batching']}")
    st = LayerStats(CFG["keep_layers"] + 1)
    if SMOKE_INF:
        smoke_inf_hook(model)
    reset_peaks()
    try:
        lg, sec, bad = run_rows(model, ids_list, starts, None, in_dev, CFG["predict_batch_size"], st, name)
        bs_used = CFG["predict_batch_size"]
    except torch.OutOfMemoryError as e:
        ph["oom"] = True
        ph["oom_rows"] = str(e).splitlines()[0][:200]
        say(f"[{name}] 실제 행 배치 16(+쪼갬) OOM → 배치 8로 한 번 더 (기록만, (a)는 실패)")
        free_model()
        st = LayerStats(CFG["keep_layers"] + 1)
        reset_peaks()
        lg, sec, bad = run_rows(model, ids_list, starts, None, in_dev, 8, st, name)
        bs_used = 8
    for h in INF_HOOK:
        h.remove()
    INF_HOOK.clear()
    n = len(ids_list)
    ph.update(rows=n, bs=bs_used, seconds=round(sec, 2), s_per_row=round(sec / n, 4), s_per_row_pure=round((sec - st.seconds) / n, 4),
              s_per_row_fold=round(sec / n / n_models_parallel, 4), s_per_row_fold_pure=round((sec - st.seconds) / n / n_models_parallel, 4),
              bad_logit_rows=bad, peaks_rows=peaks(), stats=st.summary())
    ph["overflow"] = bool(st.nan.sum() + st.inf.sum() + bad > 0)
    STATS[f"{name}_logits"] = lg
    STATS[f"{name}_maxabs"], STATS[f"{name}_nan"], STATS[f"{name}_inf"] = st.maxabs, st.nan, st.inf
    say(f"[{name}] 실제 행 {n}개 배치 {bs_used}: {sec:.1f}초 = {ph['s_per_row']}초/행 (통계 뺀 값 {ph['s_per_row_pure']}) | 초/행·fold {ph['s_per_row_fold_pure']} | "
        f"비정상 로짓 {bad}행 | 최대 메모리 {ph['peaks_rows']} | NaN {st.nan.sum()} inf {st.inf.sum()} 최대 |h| {st.maxabs.max():.1f} (층 {st.maxabs.argmax()}) | 넘침 {ph['overflow']}")
    say(f"[{name}] 층별 최대 |h| {[round(float(x), 1) for x in st.maxabs]}")
    return ph


def verdict(ph):
    """design.md 5장 기준: 각 판의 (a) OOM, (b) > 0.6초/행·fold, (c) 넘침. 안 잰 판은 None."""
    if not ph or not ph.get("measured"):
        return None
    s = ph.get("s_per_row_fold_pure")
    return dict(a_oom=bool(ph.get("oom")), b_slow=(s is None or s > CFG["max_s_per_row_fold"]), c_overflow=bool(ph.get("overflow")), s=s,
                ok=(not ph.get("oom")) and s is not None and s <= CFG["max_s_per_row_fold"] and not ph.get("overflow"))


def decide(phases):
    """design.md 5장 결론 규칙. 돌려줌: dict(case, pick, folds, s, kernel_h{6000,4000}, line)."""
    vF, vN, vB = verdict(phases.get("F")), verdict(phases.get("N")), verdict(phases.get("B"))

    def folds(s):
        return int(min(5, math.floor(CFG["budget_14b_h"] * 3600 / (6000 * s)))) if s else 0

    def load_h(name):
        ph = phases.get(name) or {}
        ld = ph.get("load") or {}
        return (ld.get("total_s") or 0) / 3600 * (2 if name == "N" else 1)  # N은 두 장에 하나씩 → 두 번 읽음

    def pack(case, pick, s, note=""):
        k = folds(s) if s else 0
        if k < 1:
            return dict(case=case, pick=None, folds=0, s=s, kernel_h=None,
                        line=f"14B 제출 경로 없음({case}: {pick} 초/행·fold {s} → fold {k}개), S1 결정 요청" + note)
        kh = {n: round(CFG["base_kernel_h"][n] + n * k * s / 3600 + load_h(pick), 2) for n in CFG["rows_hidden"]}
        return dict(case=case, pick=pick, folds=k, s=s, kernel_h=kh,
                    line=f"14B = {dict(F='fp16 두 장 나누기', N='nf4-fp16 한 장에 하나(두 장 동시)', B='nf4-bf16')[pick]}, fold {k}개 "
                         f"(초/행·fold {s}) → 4B + 8B + 14B 커널 전체 약 {kh[6000]}시간(6,000행) / {kh[4000]}시간(4,000행)" + note)

    if vF and vF["ok"]:
        return pack("1 F 통과", "F", vF["s"])
    if vF and not vF["c_overflow"] and vN and vN["ok"]:
        return pack("2 F (a)/(b) 실패, N 통과", "N", vN["s"], " | H11 끝에 nf4 1순위 일치 ≥ 0.98 점검 필요")
    if vF and vF["c_overflow"] and vN and vN["ok"]:
        return pack("3 F (c) 넘침, N 통과", "N", vN["s"], " | H11 끝에 nf4 1순위 일치 ≥ 0.98 점검 필요")
    if vF is None and vN and vN["ok"]:
        return pack("F 안 잼, N 통과", "N", vN["s"], " | F 안 잼(시간 규칙)")
    # 4. 둘 다 통과 못 함
    cands = [(n, v) for n, v in (("F", vF), ("N", vN)) if v and not v["a_oom"] and not v["c_overflow"] and v["s"] is not None]
    if cands:  # (b)만 실패 → 빠른 쪽으로 fold 수를 줄임(전체 어댑터 하나 = fold 1)
        n, v = min(cands, key=lambda x: x[1]["s"])
        return pack("4 (b)만 실패 → fold 줄임", n, v["s"])
    if vB and not vB["a_oom"] and not vB["c_overflow"] and vB["s"] is not None:
        return pack("4 F·N 넘침 → B", "B", vB["s"], " | B는 한 장 실측을 두 장 동시로 나눈 값(추정)")
    return dict(case="4 경로 없음", pick=None, folds=0, s=None, kernel_h=None, line="14B 제출 경로 없음(F·N·B 모두 실패 또는 안 잼), S1 결정 요청")


# ---- 6. 측정 ----
if os.environ.get("H2_DECIDE_ONLY") != "1":
    t = time.time()
    tok0 = AutoTokenizer.from_pretrained(BASE, padding_side="right")
    IDS, STARTS, NTRUNC, SEP = tokenize(tok0, TEXTS)
    RES["tokenize"] = dict(seconds=round(time.time() - t, 2), truncated=int(NTRUNC), sep=list(SEP), max_tokens=int(max(map(len, IDS))),
                           mean_tokens=round(float(np.mean([len(s) for s in IDS])), 1))
    say(f"토큰화 {RES['tokenize']}")
    in0 = DEVS[0]

    # 토크나이저 대조 (design.md 10.3, 기록만)
    def row_md5(a, st):
        return hashlib.md5(np.asarray(a, np.int32).tobytes() + str(int(st)).encode()).hexdigest()

    def tok_check():
        import shutil, tempfile
        n = min(CFG["tok_rows"], len(TEXTS), NF0)
        r = dict(rows=n)
        ids_k, st_k, _, _ = tokenize(tok0, TEXTS[:n])
        md5_k = [row_md5(a, b) for a, b in zip(ids_k, st_k)]
        h11cfg, h11md5 = globals().get("H11_TOKCFG"), globals().get("H11_TOK_MD5")
        kcfg = json.load(open(f"{BASE}/tokenizer_config.json"))
        if h11cfg is not None:
            hcfg = json.loads(h11cfg)
            r["config_diff_keys"] = sorted(k for k in set(kcfg) | set(hcfg) if kcfg.get(k) != hcfg.get(k))
            r["h11_cfg_md5"] = hashlib.md5(h11cfg.encode()).hexdigest()
            tmp = Path(tempfile.mkdtemp(prefix="tok_h11_"))
            for f in os.listdir(BASE):
                if f.endswith((".json", ".txt")) and not f.startswith("model"):
                    shutil.copy2(f"{BASE}/{f}", tmp / f)
            (tmp / "tokenizer_config.json").write_text(h11cfg)
            tok_h = AutoTokenizer.from_pretrained(tmp, padding_side="right")
            ids_h, st_h, _, sep_h = tokenize(tok_h, TEXTS[:n])
            diff_a = [i for i in range(n) if not (np.array_equal(ids_k[i], ids_h[i]) and st_k[i] == st_h[i])]
            r["A_same_rows"], r["A_diff_rows"] = n - len(diff_a), diff_a[:20]
            r["A_bos_pad"] = dict(kaggle=[tok0.bos_token_id, tok0.pad_token_id, tok0.eos_token_id], h11=[tok_h.bos_token_id, tok_h.pad_token_id, tok_h.eos_token_id])
            shutil.rmtree(tmp, ignore_errors=True)
        if h11md5 is not None:
            m = min(n, len(h11md5))
            diff_b = [i for i in range(m) if md5_k[i] != h11md5[i]]
            r["B_rows"], r["B_same_rows"], r["B_diff_rows"] = m, m - len(diff_b), diff_b[:20]
            r["B_ref"] = globals().get("H11_TOK_REF")
        r["all_same"] = (r.get("A_same_rows") == n) and (r.get("B_same_rows") == r.get("B_rows"))
        return r

    try:
        RES["tok_check"] = tok_check()
    except Exception as e:
        RES["tok_check"] = dict(error=f"{type(e).__name__}: {str(e)[:300]}")
    say(f"토크나이저 대조(200행, 기록만): {RES['tok_check']}")
    save()

    # F: 함수 안에서 올리고 재고 내림 (design.md 10.2). F2는 2차에서 안 잼.
    RES["phases"]["F2"] = dict(measured=False, reason="2차에서 안 잼 (design.md 10.2)")

    def phase_F():
        mF = None
        try:
            mF, tokF, infoF = build("F")
            RES["phases"]["F"] = measure_single("F", mF, tokF, infoF, in0, IDS, STARTS)
        except Exception as e:
            RES["phases"]["F"] = dict(measured=True, oom=isinstance(e, torch.OutOfMemoryError), overflow=False, s_per_row_fold_pure=None,
                                      error=f"{type(e).__name__}: {str(e)[:400]}")
            say(f"[F] 실패: {RES['phases']['F']}")
        del mF
        save()

    if time_ok("F", 0.5):
        phase_F()
        gc.collect()
        free_model()
        RES["free_after_F"] = dict(alloc_gib=alloc_now(), ok=None if CPU else all(x <= CFG["free_tol_gib"] for x in alloc_now()))
        say(f"F 내린 뒤 장별 alloc {RES['free_after_F']}" + ("" if RES["free_after_F"]["ok"] in (True, None) else " → F 덜 내림 (N 결과에 붙임)"))
        save()

    # N: nf4-fp16 GPU마다 하나, 두 스레드가 같은 행을 동시에
    if CPU:
        RES["phases"]["N"] = dict(measured=False, reason="CPU smoke (nf4는 GPU만)")
    elif not str(RES.get("bitsandbytes", "")).startswith("0."):
        RES["phases"]["N"] = dict(measured=False, reason=f"bitsandbytes 없음 {RES.get('bitsandbytes')}")
    elif time_ok("N", 0.6):
        models = {}
        try:
            for g in (0, 1):
                with torch.cuda.device(g):  # bitsandbytes 커널은 현재 장치를 씀 (H3s와 같이 장치마다 맞춤)
                    models[g] = build("N", g)
            ph = dict(measured=True, load={"total_s": round(sum(m[2]["total_s"] for m in models.values()) / 2, 1), "per_gpu": [models[g][2] for g in (0, 1)]},
                      oom=False)
            ph["free_after_F"] = RES.get("free_after_F")
            ph["alloc_after_load_gib"] = alloc_now()
            say(f"[N] 두 장에 하나씩 올림: 읽기 {ph['load']['total_s']}초(장 평균), 장별 alloc {ph['alloc_after_load_gib']}")
            ph["probes"] = []
            for g in (0, 1):
                with torch.cuda.device(g):
                    ph["probes"].append(probe_set(models[g][0], models[g][1], DEVS[g], f"N{g}"))
            ph["oom"] = any(p["oom"] for pg in ph["probes"] for p in pg if p["in_rule"])
            ph["batching"] = batch_plan(IDS, CFG["predict_batch_size"])
            res = {}

            def n_worker(g, bs):
                try:
                    torch.cuda.set_device(DEVS[g])
                    st = LayerStats(CFG["keep_layers"] + 1)
                    lg, sec, bad = run_rows(models[g][0], IDS, STARTS, None, DEVS[g], bs, st, f"N{g}")
                    res[g] = dict(lg=lg, sec=sec, bad=bad, st=st)
                except torch.OutOfMemoryError as e:
                    res[g] = dict(oom=str(e).splitlines()[0][:200])
                except Exception as e:
                    res[g] = dict(error=f"{type(e).__name__}: {str(e)[:300]}")

            def run_both(bs):
                res.clear()
                reset_peaks()
                t = time.time()
                th = [threading.Thread(target=n_worker, args=(g, bs)) for g in (0, 1)]
                [x.start() for x in th]
                [x.join() for x in th]
                return time.time() - t

            wall = run_both(CFG["predict_batch_size"])
            bs_used = CFG["predict_batch_size"]
            if any("oom" in r for r in res.values()):
                ph["oom"] = True
                ph["oom_rows"] = {g: r.get("oom") for g, r in res.items()}
                say(f"[N] 실제 행 배치 16(+쪼갬) OOM {ph['oom_rows']} → 배치 8로 한 번 더 (기록만)")
                free_model()
                wall = run_both(8)
                bs_used = 8
            errs = {g: r["error"] for g, r in res.items() if "error" in r}
            assert not errs and len(res) == 2 and all("lg" in r for r in res.values()), f"N 스레드 실패 {errs or res.keys()}"
            n = len(IDS)
            st0, st1 = res[0]["st"], res[1]["st"]
            stats_s = max(st0.seconds, st1.seconds)
            ph.update(rows=n, bs=bs_used, wall_s=round(wall, 2), per_gpu_s=[round(res[g]["sec"], 2) for g in (0, 1)],
                      per_gpu_s_per_row=[round(res[g]["sec"] / n, 4) for g in (0, 1)],
                      s_per_row_fold=round(wall / n / 2, 4), s_per_row_fold_pure=round((wall - stats_s) / n / 2, 4),
                      bad_logit_rows=[res[g]["bad"] for g in (0, 1)], peaks_rows=peaks(), stats=[st0.summary(), st1.summary()])
            ph["overflow"] = bool(sum(r["st"].nan.sum() + r["st"].inf.sum() + r["bad"] for r in res.values()) > 0)
            for g in (0, 1):
                STATS[f"N{g}_logits"] = res[g]["lg"]
                STATS[f"N{g}_maxabs"], STATS[f"N{g}_nan"], STATS[f"N{g}_inf"] = res[g]["st"].maxabs, res[g]["st"].nan, res[g]["st"].inf
            agree = {}
            if "F_logits" in STATS:
                agree["F_vs_N0"] = float((STATS["F_logits"].argmax(1) == res[0]["lg"].argmax(1)).mean())
            agree["N0_vs_N1"] = float((res[0]["lg"].argmax(1) == res[1]["lg"].argmax(1)).mean())
            ph["argmax_agree"] = agree
            say(f"[N] 실제 행 {n}개 x 2장 동시, 배치 {bs_used}: 벽시계 {wall:.1f}초, 장별 {ph['per_gpu_s']}초 → 초/행·fold {ph['s_per_row_fold_pure']} "
                f"(통계 포함 {ph['s_per_row_fold']}) | 비정상 로짓 {ph['bad_logit_rows']} | 최대 메모리 {ph['peaks_rows']} | "
                f"NaN {[int(r['st'].nan.sum()) for r in res.values()]} inf {[int(r['st'].inf.sum()) for r in res.values()]} "
                f"최대 |h| {[round(float(r['st'].maxabs.max()), 1) for r in res.values()]} | 넘침 {ph['overflow']} | 1순위 일치 {agree}")
            say(f"[N] 층별 최대 |h| GPU 0 {[round(float(x), 1) for x in st0.maxabs]}")
            RES["phases"]["N"] = ph
        except Exception as e:
            RES["phases"]["N"] = dict(measured=True, oom=isinstance(e, torch.OutOfMemoryError), overflow=False, s_per_row_fold_pure=None,
                                      error=f"{type(e).__name__}: {str(e)[:400]}")
            say(f"[N] 실패: {RES['phases']['N']}")
        for g in list(models):
            models[g] = None
        models.clear()
        free_model()
        save()

    # B: F와 N이 모두 넘칠 때만 (nf4-bf16 한 장, fold 0 앞 160행)
    vF, vN = verdict(RES["phases"].get("F")), verdict(RES["phases"].get("N"))
    if not CPU and vF and vN and vF["c_overflow"] and vN["c_overflow"] and time_ok("B", 0.3):
        try:
            torch.cuda.set_device(DEVS[0])
            mB, tokB, infoB = build("B", 0)
            sub_ids = IDS[:CFG["b_rows"]]
            RES["phases"]["B"] = measure_single("B", mB, tokB, infoB, DEVS[0], sub_ids, STARTS[:CFG["b_rows"]], n_models_parallel=2)
            RES["phases"]["B"]["note"] = "한 장 실측 / 2 = 두 장 동시 가정(추정)"
            free_model(mB)
        except Exception as e:
            RES["phases"]["B"] = dict(measured=True, oom=isinstance(e, torch.OutOfMemoryError), overflow=False, s_per_row_fold_pure=None,
                                      error=f"{type(e).__name__}: {str(e)[:400]}")
        save()
    elif "B" not in RES["phases"]:
        RES["phases"]["B"] = dict(measured=False, reason="F·N 모두 넘침이 아님(조건부 판)")

# ---- 7. 결론 ----
if os.environ.get("H2_FAKE_PHASES"):  # CPU smoke 전용: 결론 규칙 표(design.md 5장) 경우를 가짜 값으로 점검
    RES["phases"] = json.loads(os.environ["H2_FAKE_PHASES"])
D = decide(RES["phases"])
RES["verdicts"] = {k: verdict(RES["phases"].get(k)) for k in ("F", "N", "B")}
RES["decision"] = D
save()
vF, vN = RES["verdicts"]["F"], RES["verdicts"]["N"]


def _v(v):
    return "안 잼" if v is None else f"OOM {v['a_oom']}, 초/행·fold {v['s']}, 넘침 {v['c_overflow']}"


say(f"판정 입력: v16-H2 결론 = {D['line']} | F({_v(vF)}) | N({_v(vN)}) | sha 같음 {RES['sha']['all_same']} | 경우 {D['case']}"
    f" | 2차: 토큰 예산 {CFG['tok_budget']} | 토크나이저 200행 같음 {(RES.get('tok_check') or {}).get('all_same')} | F 내린 뒤 alloc {(RES.get('free_after_F') or {}).get('alloc_gib')}")
say(f"== H2 DONE == {el_h():.3f}시간")
