using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Layers.SSM;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Optimization;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks;

/// <summary>
/// S4Layer against the official state-spaces/s4 code: hippo.transition and hippo.rank_correction for the
/// initialization, SSMKernelDense.bilinear and krylov for the kernel, FFTConv's causal convolution plus D, and
/// S4Block's GELU and GLU output projection. Values from torch 2.15 in float64 (zero-order hold through
/// torch.linalg.matrix_exp of the Van Loan block).
/// </summary>
[Collection("FusedTrainingSerial")]
public class S4LayerReferenceTests
{
    private sealed record S4Case(S4HippoMethod Measure, S4Discretization Discretization, int N, int H, int L, int Rank, bool LowRank,
        double[] NormalA, double[] P, double[] B, double[] C, double[] D, double[] LogDt, double[] W, double[] Bias,
        double[] Input, double[] Kernel, double[] Output, int Unused);

    // LegsBilinear: measure=legs N=4 H=3 L=12 r=1 lowRank=True disc=bilinear
    private static readonly S4Case LegsBilinear = new(S4HippoMethod.LegS, S4Discretization.Bilinear, 4, 3, 12, 1, true,
        new double[] { -0.4827207903967606, 0.9071063109594966, 1.1345558425590643, 1.2577177939520774, -0.8207576104507827, -0.47768127138179967, 1.909644011335694, 2.3203437526877377, -1.099805368940591, -1.9217850482709329, -0.49857888793420974, 2.9853755408804306, -1.3596983598823786, -2.2994333448775732, -2.982145857183807, -0.47005768936826864, -0.49801389462591694, 0.8514025662361842, 1.0789385656320527, 1.310016043501352, -0.8656182947585214, -0.5137801452649687, 2.0011948638236188, 2.3416240632432097, -1.2535921126981933, -2.030942335402093, -0.5087386046027577, 2.93693037097099, -1.3121935056573648, -2.280421750926793, -2.852147953797256, -0.555601038134614, -0.5188802503563498, 0.9681639841590551, 1.1503691385599872, 1.3560288241511085, -0.8917257223688118, -0.5824037585427828, 1.9448649103148454, 2.296738551868997, -1.1794015914621236, -1.9706530061927372, -0.5036021839863609, 2.910802310396769, -1.3277891539249063, -2.286513696104448, -2.956260579697034, -0.5253145829157158 },
        new double[] { 0.7367941847758387, 1.2693032191057054, 1.597181245312518, 1.8299171820174553, 0.7436893953758196, 1.1996728704682362, 1.625096860998589, 1.8172393225430985, 0.7528301413429866, 1.223741698660815, 1.518701385567469, 1.8551337197886282 },
        new double[] { 1.0027051139385772, 1.7456903745271, 2.186958571252741, 2.590382658706331, 1.009979226642354, 1.708713326724887, 2.2478432580863013, 2.6837272871885096, 0.9175606316824526, 1.744770213394758, 2.2973003258765763, 2.630874968846067 },
        new double[] { -0.8108145832375699, 0.7522438271795928, 0.25344651620814146, 0.8958830707775604, -0.3452157100512797, -1.4818182737222112, -0.11001076471125099, -0.4458281530112322, 0.7753238220475741, 0.1936328483771538, -1.6308492324351012, -1.1951630801031998 },
        new double[] { 0.8837890365872553, 0.6797650174178466, -0.6402433659084887 },
        new double[] { -5.180139515352822, -5.449122117589474, -3.724030575651685 },
        new double[] { -0.3214281218256281, -0.10374383778301355, -0.49417540489201905, -0.2375052872498985, -0.07881118577104473, -0.39407876329267555, 0.13315994603655779, -0.11957573011346767, 0.22529393807623888, 0.15386601106839437, -0.06877325122259381, 0.3673205056421992, 0.13213511750016704, 0.31027435210629906, -0.158205276059887, 0.043669289668455624, -0.3037031148852466, 0.4961411901186279 },
        new double[] { -0.2567845356936729, -0.24313253277289726, -0.426809927609034, -0.24219688100326342, 0.2631285325440532, 0.19789357068308133 },
        new double[] { 0.03392818243710029, 0.013749583618419497, -0.7145797210329641, 0.4695680987474934, -1.0338667223549824, 0.6658894397639671, 1.5239375129901318, -1.5246860380991518, -2.466229231351318, 0.6168787551543194, 2.547897815483126, -1.0009248488718936, -1.2506957588019882, 0.5889689337804737, -0.8407215900583078, -0.5060254839367364, -0.34811746668377785, 0.5320020862917986, -0.40530236139311865, 0.2778828400801602, -0.17653325889357535, -0.8446711036516033, -0.31982625774322104, -0.9503996651679186, 0.006514985869748843, -1.1238662275656366, -1.092894369295243, 1.4569618153052555, -0.05318422030534141, -0.05390202547204295, 0.511536419917619, -0.4208570025488712, -0.22853536747815809, 0.4251487353319089, 0.2824158422444015, -1.1592967269324297, 0.8333425966696618, -0.590434943289043, -1.0560789503141859, -0.9004750699990517, -0.3905453443553229, 1.6273002546230673, -1.1755359049207805, 0.16007589253434076, -2.1378243580905774, -0.0015669331451969059, 0.8995664174760071, -0.23666332206145513, -0.6293549238833419, 0.23151106405853766, 0.7001517511506504, 0.6636575710174066, 1.9724738539297917, 0.20916747233627678, -0.5924100997529326, -0.12597918998664273, -0.07249854561981205, 0.10873738347811868, -0.03002781322943489, 0.1739659388962034, -1.6708500606151127, 0.8296289560400428, -0.5747392689210323, -1.1731586964470246, 0.6377511596414357, 1.317326007386082, 0.4930281494994427, 0.16115931384552032, -0.9322203053719521, 2.8715673378134987, 0.8802586206615082, -1.1392946703429758 },
        new double[] { 0.01841473233458462, 0.01728060051831134, 0.016189103774688074, 0.015138915588360533, 0.014128746692576535, 0.013157344083157703, 0.01222349005770236, 0.0113260012793861, 0.010463727864742256, 0.009635552494819923, 0.00884038954913206, 0.008077184261820879, -0.018374866416222546, -0.017938843915904328, -0.017512774651015008, -0.017096447807704734, -0.01668965667178197, -0.016292198555100848, -0.015903874723173797, -0.015524490323990583, -0.01515385431802522, -0.01479177940941239, -0.014438081978275407, -0.014092582014187768, -0.12377895574903203, -0.09178967495774512, -0.06440808294853873, -0.04109744501535785, -0.021376855602389683, -0.004815820890069878, 0.008970656233240719, 0.020326534017400023, 0.029558773730915568, 0.036941003152323265, 0.04271683592658093, 0.04710287800773267 },
        new double[] { -0.0931427507378978, -0.06725139690153985, -0.2943471585098756, -0.16165918400084378, -0.17059582318051253, -0.28364051304246096, -0.1696807812341537, 0.08403626283249463, -0.868914120073831, -0.03179691023245274, -0.10839699166308522, -0.2911235404000124, -0.03742642689784652, -0.0183995906231543, -0.2733118374833765, -0.10346813264395686, -0.13792495900116195, -0.19926956300313559, -0.08345472043953657, -0.11178106358660114, -0.21200461168953136, -0.06129322349126431, -0.015338585228615852, -0.2880219975421029, -0.07964749104246426, 0.0036100695815725332, -0.361608045788657, -0.2334263123707108, -0.18278686265037447, -0.4521286863284168, -0.1508235272330562, -0.12810702938867097, -0.3265645061090426, -0.1034723835940296, -0.039382254332102046, -0.391632112771057, -0.1539793295226411, -0.04545554164363622, -0.47237940763590924, -0.10425133651633524, -0.1501393481594415, -0.18471347748024783, -0.002755810582502745, 0.09923667249434308, -0.41501255407921067, -0.0771558864842304, -0.12708294302360065, -0.21618812169904777, -0.0954592425121294, -0.16185230708897638, -0.16917142668419613, -0.11039364963862172, -0.24198496017996773, -0.21438484508888012, -0.09425564459344599, -0.12226950884613215, -0.2036754971110168, -0.12285270507117815, -0.15138380382275615, -0.2356104076727819, -0.06695461917429706, -0.10699056086885114, -0.2103416290593611, -0.09033016034386626, -0.17590160769264404, -0.15544682028080964, -0.11968608654309391, -0.07586314974404255, -0.35130300667605124, -0.29726742903166264, -0.1557450718108928, -0.7106428897563883 },
        0);
    // LegsZoh: measure=legs N=4 H=2 L=9 r=1 lowRank=True disc=zoh
    private static readonly S4Case LegsZoh = new(S4HippoMethod.LegS, S4Discretization.ZOH, 4, 2, 9, 1, true,
        new double[] { -0.4905473309103232, 0.8398879817104012, 1.0973808115803003, 1.2008022864003025, -0.7760400346483936, -0.4427917063981388, 1.920220531260317, 2.329978176814303, -1.1039734552600124, -1.9641828149249119, -0.45112162744369777, 2.9425120642168503, -1.3393168507351936, -2.3308951852458657, -2.9352919879877652, -0.5049599025858694, -0.4727355643017658, 0.8356661187909067, 1.1243753811054884, 1.278261953360806, -0.8239521551659315, -0.49059824565096594, 1.9530202235104746, 2.311813043126433, -1.1685718637575617, -1.8973326232965053, -0.3971648590828811, 2.876117766388032, -1.4093462288900194, -2.3665294181711367, -2.915966946877108, -0.49356421712629656 },
        new double[] { 0.7610239032235124, 1.260866415006964, 1.5916674207029538, 1.8850306006494892, 0.6986187563003908, 1.2681678819521645, 1.5246530319951521, 1.8497357520780549 },
        new double[] { 1.0121469426549368, 1.822121850491344, 2.1978447717137697, 2.5917982881077437, 0.9718356400747981, 1.7805144176257854, 2.2243177021551985, 2.7119686620264387 },
        new double[] { -1.872529517606024, 1.128523141900478, 1.0348662399295387, -1.4186656898014849, 0.15358188653595775, 1.2157576351945363, 0.08791904230952238, 0.99970142215178 },
        new double[] { 2.3748869133171437, 0.2739322545923299 },
        new double[] { -5.0325559594093034, -6.004359448997942 },
        new double[] { -0.3282229849181655, -0.3187937737690132, 0.10380551726243858, -0.38736714488868174, -0.4800892511625785, 0.3329969641884205, -0.4005888820673592, -0.049415464448237856 },
        new double[] { -0.011501426916030622, 0.12027240838356235, 0.004014482401596631, 0.4373431437289681 },
        new double[] { -0.00895629811039896, -0.7421554551991772, 0.477929298799656, -0.07658841293719656, -1.2541866619736308, -0.885066581450772, 1.766779317484588, 0.3543505953235256, 0.4163865350301778, -0.27655171832101155, -0.6897195637660919, 0.8916558155709342, -0.10462645267369168, -0.7591081117479301, -0.13412851934954786, -0.9056060167223513, 0.19004583859111193, 1.12922763006904, -0.8360851661432465, 1.428544005170784, -0.6676199486614574, 0.15341216272393984, -0.8363865253041882, -0.22223516635433505, 0.047404412494126226, -0.4346849461734271, -0.7028878955725052, -0.6778861906636612, -0.8211599492508597, -1.570079992924429, -0.2629696110774594, 0.4011582096101373, 0.9084019250927495, 0.6471027285461044, 2.457336522342424, 0.31868163507784153 },
        new double[] { -0.007467157709770883, -0.0062635281677911065, -0.005139692454480545, -0.004092113720427148, -0.0031173888704919325, -0.002212243818313326, -0.0013735289054923848, -0.0005982144797727906, 0.00011661337327370513, 0.012755778610106665, 0.012501213056802515, 0.01225063525170934, 0.012003992428206232, 0.011761232446298323, 0.011522303785661766, 0.011287155538762798, 0.011055737404050085, 0.010827999679219593 },
        new double[] { 0.017523583085657966, 0.05738950092847681, -0.17305146894964873, -0.10230737425948741, 0.02049868584720512, 0.052939387991075684, -0.8494690775789012, -0.280665041482568, -0.13646750705214222, -0.0824726735170111, -0.025071389942575916, 0.11864863915032496, 0.03343221196992385, 0.075028615006055, 0.04051038994820409, 0.07582666467903759, -0.09744195835798239, 0.048614070103830974, -0.05935275920294498, 0.13711011062343179, 0.0013380824825515866, 0.09849468345161044, 0.007276747799228853, 0.07864889528418456, -0.0051551412631429365, 0.04936053970523417, 0.02675859710544959, 0.07390250315379811, 0.03897420197708615, 0.05396455582685481, 0.008647164305159157, 0.11843253467403102, -0.41388300926361127, -0.21197231906348482, -1.2505918265003528, -0.23988012897451685 },
        0);
    // LagtNormalOnly: measure=lagt N=4 H=2 L=8 r=1 lowRank=False disc=bilinear
    private static readonly S4Case LagtNormalOnly = new(S4HippoMethod.LagT, S4Discretization.Bilinear, 4, 2, 8, 1, false,
        new double[] { 0.10204595606925924, 0.372216748434291, 0.520904942336289, 0.4716115196936036, -0.5226324646055222, -0.010779858154488184, 0.39900069354263756, 0.48840338111779064, -0.543260653813747, -0.3338500241677558, 0.0112893306613962, 0.48236846028292035, -0.5140643709075674, -0.5334023173054474, -0.552757527560256, -0.019540048861732627, 0.024097269425339407, 0.4880723196713318, 0.5478879351479883, 0.4900098935466711, -0.4987870217461667, 0.07729104256064072, 0.5272552761343824, 0.4747385632192992, -0.5091419487298866, -0.4729737434122598, 0.09675440170494276, 0.4865189836329044, -0.5121779339539552, -0.4498843199362153, -0.5443229971580292, -0.01458601162199309 },
        new double[] { 0.7512337295593717, 0.7361242819960925, 0.7116826163506652, 0.7406119989279716, 0.5656986658443595, 0.7581721220615516, 0.6591245431961404, 0.6236757890537491 },
        new double[] { 1.01382228797605, 1.0350272442674695, 0.9777616272158608, 0.9461797079949597, 1.0013062416767018, 0.997362634587856, 1.0702799083009047, 1.0373703993739676 },
        new double[] { 0.19381564626462, 1.1116332052239921, -0.20552304990579248, -0.9258995736483681, 0.584058311025248, 0.5825384186556901, -0.2148289111268558, -0.7828085779639662 },
        new double[] { 0.22915390521326254, -2.4938942784579905 },
        new double[] { -6.002198114588189, -6.077500470986404 },
        new double[] { 0.24686038564983792, 0.2522234183692774, 0.06697787445291226, 0.42107967728292994, -0.2942249517709812, 0.35090112459165146, -0.3310126886729138, 0.4643577208942796 },
        new double[] { 0.12369272810615173, 0.10688378801001475, 0.4705587631326238, 0.28703271378877104 },
        new double[] { 0.32802009254257697, -0.6092161379498706, 1.5906402313231438, -1.1912266816177808, 0.354531946286926, -1.0484055185445111, 1.4059629431348852, -0.021651229055558368, -0.3722505640006159, -1.7181849497326165, 1.6818255450666806, 0.7527785926973876, 0.753563837509362, 1.1378812589177814, 0.3492265781230293, -0.6392466105764212, -0.8002412270301018, -0.800199979361005, 1.3700723413337117, -1.4603812011954127, -0.5963695117707888, -0.32124391928619556, 0.22461902534909414, 0.5753493885078089, -1.2490970090955427, -1.730013451272522, -0.004414232621967487, 1.2135638252860816, 0.7570580592965243, 0.21565078369996044, -0.3171556440173552, 0.2932336958002246 },
        new double[] { 0.0006747078184436341, 0.000688303470639133, 0.0007018819493496177, 0.0007154431343795605, 0.0007289869056752813, 0.0007425131433259611, 0.000756021727564643, 0.0007695125387692427, 0.000290923968483286, 0.00030464501917489223, 0.00031836295313786723, 0.00033207766356763493, 0.00034578904366147525, 0.0003594969866193467, 0.00037320138564470376, 0.0003869021339453153 },
        new double[] { -0.14251750366186233, 0.44571976418851433, -0.261582779134331, 1.0302314065287672, -0.2550801451205427, 0.8451101335129328, 0.10225191928040818, 0.09998248912451345, -0.3196693004330784, 1.4489617452401622, 0.12658940329196733, 0.08915784889433852, 0.09292995663382082, 0.07554698205972324, -0.15203479912294376, 0.472963256131128, -0.2135799718875779, 0.5869931875998686, -0.294087303827658, 1.2718263911532846, -0.04341210578956231, 0.1987334659477436, 0.10130395336810792, 0.042458880243133025, -0.3236365243064204, 1.4396145440197134, 0.07671387309971275, 0.060131684585417046, 0.12260175654147099, 0.042794786087740413, 0.1037640943018717, 0.02115514925901578 },
        0);
    // LegtRank2: measure=legt N=4 H=2 L=8 r=2 lowRank=True disc=bilinear
    private static readonly S4Case LegtRank2 = new(S4HippoMethod.LegT, S4Discretization.Bilinear, 4, 2, 8, 2, true,
        new double[] { -0.032589557630584375, 0.8572895391681498, 0.08318619956955985, 1.355833043023908, -0.948095268513671, -0.0002601632085961548, 1.9053184860542889, 0.007431576162601761, -0.08040938920931945, -1.9244030792598659, 0.011769045936872738, 3.0368211931213818, -1.3070434047087003, 0.02552733308488253, -3.0326957257980203, 0.11263645623620183, -0.09578227789791492, 0.9211154965755628, -0.016495203693692485, 1.2788433296359054, -0.8988396543308902, -0.03360073403293235, 1.955501127716158, -0.005502934763902135, 0.07412855815169285, -2.027971874275976, -0.00015404823329254799, 2.913437102133729, -1.2840820631593923, -0.10590300210925296, -2.9752246090547825, 0.010508646366805542 },
        new double[] { -0.07421342919981756, 1.2740056505344985, 0.00893567145591981, 1.921171531922325, 0.7550660241202731, -0.048992728318733844, 1.541249042189713, -0.01016662428859513, 0.037397986298156737, 1.2672932359403664, -0.035484243535434244, 1.8404688341242044, 0.6672156354282212, -0.029211911457867352, 1.5692426612059533, -0.006590752384513222 },
        new double[] { 0.6029057234248856, 0.8407052207951171, 1.1035977703984339, 1.3458045419869968, 0.4523462967215037, 0.8475940463283181, 1.1186999128079456, 1.3615829528831587 },
        new double[] { -1.3160148587467566, 1.3714694572870232, -0.35245736590160387, 0.1694164211036251, 0.8470883039345106, 0.6607929217270263, 1.059231886175497, 0.17319781643187807 },
        new double[] { -0.019613353374506273, 0.3164785392796004 },
        new double[] { -5.832557327405752, -6.5452355888139735 },
        new double[] { 0.2877274984582051, 0.12177806539602365, -0.26249518237616276, 0.005893194211006425, -0.42858177792478347, 0.20008732052281342, 0.026725455966056355, 0.20464786444001548 },
        new double[] { -0.41183062699042094, 0.14481502330125362, -0.1296641168552375, -0.0006914340063919333 },
        new double[] { -0.9764345880627332, -0.07803901853109632, 0.7979857101860429, 2.426220501220823, -1.0318629950946103, 1.0090402997688306, -0.6043409584858992, -0.15252930610285104, -1.4811916182972398, -1.4789857368704227, -0.7784606028005082, -1.1931106223006203, -0.0035543906764923003, -0.7025144637985207, 1.2506970737478889, 0.153019711281495, 0.1652381892572177, 1.137435198692834, 0.5181122690366925, -0.03733298208606922, -0.09072336166740325, -0.12094863720166933, 1.076721956055248, 0.7830856166867024, 0.36591795790617554, 0.7988293270822742, -0.5445332988553511, 0.5110228046676667, -1.4123336629703387, 1.3472705522559003, 0.09004825886490181, 0.18339300077143716 },
        new double[] { 0.0005510224269608547, 0.0004900659747829333, 0.0004311210996398718, 0.00037414865400491634, 0.0003191099918362936, 0.0002659669639367096, 0.0002146819133457792, 0.000165217670765184, 0.003393285583983776, 0.003385821574028125, 0.0033783156297106493, 0.0033707682425254005, 0.003363179901539483, 0.0033555510934002407, 0.003347882302342425, 0.003340174010195355 },
        new double[] { -0.18857952532464092, 0.07164616124972135, -0.3181319483177914, 0.1407190827324877, -0.23333608034177272, 0.09581405407652992, -0.18800382470440946, 0.07077308148001057, -0.16021127721621445, 0.057466750471911916, -0.16457007094094006, 0.05870008702194588, -0.17407324238476155, 0.0625600706669085, -0.1996846301492978, 0.0743263928080047, -0.24045890387583632, 0.09793343259644907, -0.19255207144742925, 0.07165422047259479, -0.18896601165420954, 0.07062226916461273, -0.22525257306433602, 0.08836180896414421, -0.22520878654689686, 0.08938378429186515, -0.2115530724562573, 0.08333510478324734, -0.2505691677502124, 0.10594275166290235, -0.20066331014824998, 0.07651688243519207 },
        0);
    // Fourier: measure=fourier N=4 H=2 L=8 r=1 lowRank=True disc=bilinear
    private static readonly S4Case Fourier = new(S4HippoMethod.Fourier, S4Discretization.Bilinear, 4, 2, 8, 1, true,
        new double[] { -0.040096571262672374, -0.06621794978140726, -0.012418081104762427, 0.021022261903276076, 0.05680232662448214, 0.00548531996609041, -0.027632366026811624, -0.03923901776721392, 0.037437288536729556, 0.08173915214792887, 0.013638438792236088, -3.2032590867913315, -0.04791326027180444, 0.08000095444995559, 3.1517367756152237, -0.08660674212197925, -0.004184809640851291, -0.05816129867223743, -0.03146440470307773, -0.024400291163842874, -0.03566566858161218, 0.027668923517664475, -0.0031542985962644578, -0.02947156290163024, 0.02048189132785585, 0.0414927653530662, -0.08215116857028386, -3.1544291599080676, -0.04903736780220063, -0.008657761243101603, 3.0771217162521003, 0.00103451970187956 },
        new double[] { 0.9981057129477966, -0.015216887547924449, 1.361817237117083, -0.019809516523654636, 0.9454335549152145, -0.06776043731023698, 1.4254528489960898, -0.055467496894568306 },
        new double[] { 1.0585148050589146, 0.03582938279369181, 1.314322727750609, 0.0136064434706244, 0.9449141686209478, 0.0016528610079134599, 1.4163951620015662, -0.09942148941155604 },
        new double[] { -0.23342252376577002, -0.255790031399391, 0.9620005318430944, -1.1814468079562157, 0.7380418978456841, -1.0989727630364063, -0.33129089269991674, -0.8404731684222111 },
        new double[] { 1.448731288921672, 0.5682130997882933 },
        new double[] { -3.4933823089245526, -3.8020758702486073 },
        new double[] { 0.1842052123845983, -0.03617563991663275, -0.2781114408355453, 0.14094014148131095, -0.39291050386271353, 0.19222227464482988, 0.13538679989071079, -0.12348747441230778 },
        new double[] { 0.2985233458061055, -0.30597452399295544, -0.10954108620227843, 0.297933886097021 },
        new double[] { 0.10302313848680769, -0.8649727462818201, 0.8957830431894438, -1.298481208246912, -1.2011155488035266, -1.282491794740462, 0.9669722789332148, -0.36060836889927, -0.9710363785210655, -1.1360213941896466, 0.42113113746240616, -1.054840662577835, -1.2720782100976422, 0.6139930624688609, -1.1967077271925706, -0.32243815075139726, -0.006761540346521785, -0.4453353669298123, -0.05409396159544828, 1.3387734990547715, -0.516894152589275, -1.2593071588782276, -1.8367457051936795, -0.20476611683386706, -0.3522570104112305, 0.2650909069303235, -0.4642445916374816, -0.4786384630527245, -0.7213157478486046, -0.5197597723701788, 0.1602267063174243, -0.3803527272151388 },
        new double[] { 0.02656117298691589, 0.01953759051435132, 0.012862219478071375, 0.006561592782468543, 0.0006583840827749585, -0.004828580680492259, -0.009884283293480792, -0.014497446536990088, 0.005795039297649228, 0.0036455173653999967, 0.0016877163712062694, -8.195527212348334e-05, -0.0016675636904494584, -0.0030736172053506677, -0.004305033608668297, -0.005367107192949551 },
        new double[] { 0.1729214570224791, -0.19690718889958767, 0.22605867275959612, -0.2367650173805449, 0.1662657983582086, -0.1938278445205029, 0.2187016594144185, -0.2298150834675337, 0.16334825878669312, -0.19226117967129017, 0.19419185663713903, -0.21008252577183018, 0.09615805521269787, -0.14698892850364223, 0.14970077583189448, -0.18234937578757932, 0.1585641910602727, -0.1877094801651174, 0.02828537416624386, -0.10529173780634438, 0.15984138467204304, -0.19056381040856551, 0.15000197606608395, -0.1818263917777735, 0.11477435193174677, -0.16069917146780022, 0.14883219807618792, -0.18313142471557844, 0.1513545857985989, -0.18457266684347082, 0.16476080520911798, -0.19058962390011447 },
        0);

    public static IEnumerable<object[]> Cases()
    {
        yield return new object[] { nameof(LegsBilinear) };
        yield return new object[] { nameof(LegsZoh) };
        yield return new object[] { nameof(LagtNormalOnly) };
        yield return new object[] { nameof(LegtRank2) };
        yield return new object[] { nameof(Fourier) };
    }

    private static S4Case Get(string name) => name switch
    {
        nameof(LegsBilinear) => LegsBilinear,
        nameof(LegsZoh) => LegsZoh,
        nameof(LagtNormalOnly) => LagtNormalOnly,
        nameof(LegtRank2) => LegtRank2,
        _ => Fourier,
    };

    private static void Load(Tensor<double> target, double[] values)
    {
        Assert.Equal(target.Length, values.Length);
        AiDotNetEngine.Current.TensorCopy(new Tensor<double>(values, target.Shape.ToArray()), target);
    }

    [Fact]
    public void CausalConvolution_RecordsTheMixedSignalKernelDerivative()
    {
        using var layer = new S4Layer<double>(1, 1, 2);
        var signal = new Tensor<double>(new[] { 2.0 }, new[] { 1, 1, 1 });
        var kernel = new Tensor<double>(new[] { 3.0 }, new[] { 1, 1 });
        using var tape = new GradientTape<double>(new GradientTapeOptions { Persistent = true });
        var y = layer.CausalConvolution(signal, kernel);
        var first = tape.ComputeGradients(y, new[] { signal }, createGraph: true)[signal];
        var mixed = tape.ComputeGradients(first, new[] { kernel })[kernel];
        AssertClose(new[] { 1.0 }, mixed.ToArray(), 1e-10);
    }

    [Fact]
    public void Kernel_RecordsTheMixedOutputInputDerivative()
    {
        using var layer = new S4Layer<double>(1, 1, 2, useLowRankCorrection: false);
        // With A = -I and dt = 1 the bilinear discretization gives K[0] = 2/3 C B.
        Load(layer.NormalA, new[] { -1.0, 0.0, 0.0, -1.0 });
        Load(layer.LogStep, new[] { 0.0 });
        using var tape = new GradientTape<double>(new GradientTapeOptions { Persistent = true });
        var kernel = layer.ComputeKernel(1);
        var first = tape.ComputeGradients(kernel, new[] { layer.OutputMatrix }, createGraph: true)[layer.OutputMatrix];
        var sum = AiDotNetEngine.Current.ReduceSum(first, new[] { 0, 1 }, false);
        var mixed = tape.ComputeGradients(sum, new[] { layer.InputMatrix })[layer.InputMatrix];
        AssertClose(new[] { 2.0 / 3.0, 2.0 / 3.0 }, mixed.ToArray(), 1e-10);
    }

    private static S4Layer<double> Build(S4Case c)
    {
        var layer = new S4Layer<double>(c.L, c.H, c.N, c.Measure, c.Discretization, c.LowRank, c.Rank);
        Load(layer.NormalA, c.NormalA);
        if (c.LowRank) Load(layer.LowRankP ?? throw new InvalidOperationException("P is missing."), c.P);
        else Assert.Null(layer.LowRankP);
        Load(layer.InputMatrix, c.B);
        Load(layer.OutputMatrix, c.C);
        Load(layer.Skip, c.D);
        Load(layer.LogStep, c.LogDt);
        Load(layer.OutputWeights, c.W);
        Load(layer.OutputBias, c.Bias);
        return layer;
    }

    private static void AssertClose(double[] expected, double[] actual, double tolerance)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - actual[i]) <= tolerance * (1 + Math.Abs(expected[i])),
                $"index {i}: expected {expected[i]:R}, got {actual[i]:R}");
    }

    [Theory]
    [MemberData(nameof(Cases))]
    public void Kernel_MatchesOfficialKrylovOfDiscretizedSystem(string name)
    {
        var c = Get(name);
        var layer = Build(c);
        AssertClose(c.Kernel, layer.ComputeKernel(c.L).ToArray(), 1e-9);
    }

    [Theory]
    [MemberData(nameof(Cases))]
    public void Forward_MatchesOfficialS4Block(string name)
    {
        var c = Get(name);
        var layer = Build(c);
        var output = layer.Forward(new Tensor<double>(c.Input, new[] { 2, c.L, c.H }));
        Assert.Equal(new[] { 2, c.L, c.H }, output.Shape.ToArray());
        AssertClose(c.Output, output.ToArray(), 1e-9);
    }

    [Theory]
    [InlineData(S4HippoMethod.LegS, new double[] { -1.0, 0.0, 0.0, 0.0, -1.7320508075688772, -2.0, 0.0, 0.0, -2.23606797749979, -3.8729833462074175, -3.0, 0.0, -2.6457513110645907, -4.582575694955841, -5.916079783099616, -4.0 }, new double[] { 1.0, 1.7320508075688772, 2.23606797749979, 2.6457513110645907 })]
    [InlineData(S4HippoMethod.LegT, new double[] { -0.5, 0.8660254037844386, -1.118033988749895, 1.3228756555322954, -0.8660254037844386, -1.4999999999999998, 1.9364916731037085, -2.29128784747792, -1.118033988749895, -1.9364916731037085, -2.5000000000000004, 2.9580398915498085, -1.3228756555322954, -2.29128784747792, -2.9580398915498085, -3.5000000000000004 }, new double[] { 0.5, 0.8660254037844386, 1.118033988749895, 1.3228756555322954 })]
    [InlineData(S4HippoMethod.LagT, new double[] { -0.5, 0.0, 0.0, 0.0, -1.0, -0.5, 0.0, 0.0, -1.0, -1.0, -0.5, 0.0, -1.0, -1.0, -1.0, -0.5 }, new double[] { 1.0, 1.0, 1.0, 1.0 })]
    [InlineData(S4HippoMethod.Fourier, new double[] { -1.0, 0.0, -1.4142135623730951, 0.0, 0.0, 0.0, 0.0, 0.0, -1.4142135623730951, 0.0, -2.0000000000000004, -3.141592653589793, 0.0, 0.0, 3.141592653589793, 0.0 }, new double[] { 1.0, 0.0, 1.4142135623730951, 0.0 })]
    public void Initialization_ReproducesOfficialHippoTransition(S4HippoMethod measure, double[] a, double[] b)
    {
        int rank = measure == S4HippoMethod.LegT ? 2 : 1;
        var layer = new S4Layer<double>(8, 2, 4, measure, lowRankRank: rank);
        var normal = layer.NormalA.ToArray();
        var p = (layer.LowRankP ?? throw new InvalidOperationException("P is missing.")).ToArray();
        for (int h = 0; h < 2; h++)
        {
            for (int i = 0; i < 4; i++)
            {
                for (int j = 0; j < 4; j++)
                {
                    double correction = 0;
                    for (int k = 0; k < rank; k++) correction += p[(h * rank + k) * 4 + i] * p[(h * rank + k) * 4 + j];
                    Assert.Equal(a[i * 4 + j], normal[h * 16 + i * 4 + j] - correction, 12);
                }
            }
        }

        AssertClose(b.Concat(b).ToArray(), layer.InputMatrix.ToArray(), 1e-12);
        var dt = layer.LogStep.ToArray().Select(Math.Exp).ToArray();
        Assert.All(dt, v => Assert.InRange(v, 0.001, 0.1));
    }

    [Theory]
    [InlineData(S4Discretization.Bilinear)]
    [InlineData(S4Discretization.ZOH)]
    public void StepConstraint_KeepsTheLongKernelBounded(S4Discretization discretization)
    {
        const int length = 1024, width = 2, order = 8;
        var layer = new S4Layer<double>(length, width, order, S4HippoMethod.LegS, discretization, dtMin: 0.1, dtMax: 0.1);

        // The initialization is stable, so the constraint must not touch it.
        var initial = layer.NormalA.ToArray();
        layer.ConstrainParametersAfterOptimizerStep();
        Assert.Equal(initial, layer.NormalA.ToArray());

        // An update that pushes the state matrix's spectrum into the right half plane.
        var unstable = (double[])initial.Clone();
        for (int h = 0; h < width; h++)
            for (int i = 0; i < order; i++)
                unstable[(((h * order) + i) * order) + i] += 5.0;
        Load(layer.NormalA, unstable);
        Load(layer.LowRankP ?? throw new InvalidOperationException("P is missing."), new double[width * order]);
        Assert.Contains(layer.ComputeKernel(length).ToArray(), v => !(Math.Abs(v) < 1e6));

        layer.ConstrainParametersAfterOptimizerStep();

        // ||A'|| <= 1, so |K_k| <= ||C|| ||B'||, and ||B'|| <= dt ||B|| for a dissipative A.
        var b = layer.InputMatrix.ToArray();
        var c = layer.OutputMatrix.ToArray();
        var kernel = layer.ComputeKernel(length).ToArray();
        for (int h = 0; h < width; h++)
        {
            double bNorm = Math.Sqrt(Enumerable.Range(h * order, order).Sum(i => b[i] * b[i]));
            double cNorm = Math.Sqrt(Enumerable.Range(h * order, order).Sum(i => c[i] * c[i]));
            for (int k = 0; k < length; k++)
                Assert.InRange(Math.Abs(kernel[(h * length) + k]), 0.0, (0.1 * bNorm * cNorm) + 1e-6);
        }
    }

    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(3)]
    [InlineData(17)]
    [InlineData(100)]
    public void Kernel_OfAShorterLength_IsThePrefixOfALongerOne(int length)
    {
        // Each length factors the powers of A' into other blocks.
        var layer = new S4Layer<double>(sequenceLength: 256, modelDimension: 2, stateDimension: 8);
        var whole = layer.ComputeKernel(256).ToArray();
        var expected = Enumerable.Range(0, 2).SelectMany(h => whole.Skip(h * 256).Take(length)).ToArray();
        AssertClose(expected, layer.ComputeKernel(length).ToArray(), 1e-9);
    }

    [Theory]
    [InlineData(S4Discretization.Bilinear, S4HippoMethod.LegS, true, 1, 1)]
    [InlineData(S4Discretization.Bilinear, S4HippoMethod.LegS, true, 1, 2)]
    [InlineData(S4Discretization.Bilinear, S4HippoMethod.LegT, true, 2, 33)]
    [InlineData(S4Discretization.Bilinear, S4HippoMethod.LagT, false, 1, 100)]
    [InlineData(S4Discretization.ZOH, S4HippoMethod.LegS, true, 1, 1)]
    [InlineData(S4Discretization.ZOH, S4HippoMethod.LegT, true, 2, 33)]
    [InlineData(S4Discretization.ZOH, S4HippoMethod.LagT, false, 1, 100)]
    public void Kernel_AndItsGradient_MatchTheEngineOperations(
        S4Discretization discretization, S4HippoMethod measure, bool lowRank, int rank, int length)
    {
        const int width = 3, order = 6;
        var layer = new S4Layer<double>(length, width, order, measure, discretization, lowRank, rank);
        var sources = new List<Tensor<double>> { layer.NormalA, layer.InputMatrix, layer.OutputMatrix, layer.LogStep };
        if (layer.LowRankP is { } p) sources.Add(p);
        var weights = new Tensor<double>(
            Enumerable.Range(0, width * length).Select(i => Math.Sin(1.0 + i)).ToArray(), new[] { width, length });

        (double[] Kernel, double[][] Gradients) Differentiate(Func<Tensor<double>> compute)
        {
            var engine = AiDotNetEngine.Current;
            using var tape = new AiDotNet.Tensors.Engines.Autodiff.GradientTape<double>();
            var kernel = compute();
            var loss = engine.ReduceSum(engine.TensorMultiply(kernel, weights), new[] { 0, 1 }, false);
            var gradients = tape.ComputeGradients(loss, sources: sources.ToArray());
            return (kernel.ToArray(), sources.Select(source => gradients[source].ToArray()).ToArray());
        }

        var expected = Differentiate(() => layer.ComputeKernelWithEngine(length));
        var actual = Differentiate(() => layer.ComputeKernel(length));
        AssertClose(expected.Kernel, actual.Kernel, 1e-11);
        for (int i = 0; i < sources.Count; i++) AssertClose(expected.Gradients[i], actual.Gradients[i], 1e-10);
        Assert.All(expected.Gradients, gradient => Assert.Contains(gradient, value => value != 0.0));

        // Under a tape both take the engine's operations. The CPU kernel runs only without one.
        OnTheCpu(() => AssertClose(expected.Kernel, layer.ComputeKernel(length).ToArray(), 1e-11));
    }

    private static void OnTheCpu(Action check)
    {
        var engine = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            Assert.Null(GradientTape<double>.Current);
            check();
        }
        finally
        {
            AiDotNetEngine.Current = engine;
        }
    }

    [Theory]
    [InlineData(1, 1)]
    [InlineData(2, 2)]
    [InlineData(3, 33)]
    [InlineData(1, 64)]
    public void Convolution_AndItsGradient_MatchTheDirectSum(int batch, int length)
    {
        const int width = 2;
        var layer = new S4Layer<double>(length, width, 4);
        double Value(int seed, int i) => Math.Sin(seed + 1.7 * i);
        var u = Enumerable.Range(0, batch * width * length).Select(i => Value(1, i)).ToArray();
        var k = Enumerable.Range(0, width * length).Select(i => Value(2, i)).ToArray();
        var g = Enumerable.Range(0, u.Length).Select(i => Value(3, i)).ToArray();
        var expected = new double[u.Length];
        var signalGradient = new double[u.Length];
        var kernelGradient = new double[k.Length];
        for (int b = 0; b < batch; b++)
            for (int h = 0; h < width; h++)
                for (int t = 0; t < length; t++)
                    for (int j = 0; j <= t; j++)
                    {
                        int row = ((b * width) + h) * length;
                        expected[row + t] += k[(h * length) + j] * u[row + t - j];
                        signalGradient[row + t - j] += k[(h * length) + j] * g[row + t];
                        kernelGradient[(h * length) + j] += u[row + t - j] * g[row + t];
                    }

        foreach (bool withEngine in new[] { false, true })
        {
            var engine = AiDotNetEngine.Current;
            var signal = new Tensor<double>((double[])u.Clone(), new[] { batch, width, length });
            var kernel = new Tensor<double>((double[])k.Clone(), new[] { width, length });
            using var tape = new AiDotNet.Tensors.Engines.Autodiff.GradientTape<double>();
            var y = withEngine ? layer.CausalConvolutionWithEngine(signal, kernel) : layer.CausalConvolution(signal, kernel);
            var weights = new Tensor<double>((double[])g.Clone(), new[] { batch, width, length });
            var loss = engine.ReduceSum(engine.TensorMultiply(y, weights), new[] { 0, 1, 2 }, false);
            var gradients = tape.ComputeGradients(loss, sources: new[] { signal, kernel });
            AssertClose(expected, y.ToArray(), 1e-11);
            AssertClose(signalGradient, gradients[signal].ToArray(), 1e-11);
            AssertClose(kernelGradient, gradients[kernel].ToArray(), 1e-11);
        }

        OnTheCpu(() => AssertClose(expected, layer.CausalConvolution(
            new Tensor<double>(u, new[] { batch, width, length }), new Tensor<double>(k, new[] { width, length })).ToArray(), 1e-11));
    }

    [Fact]
    public void StepConstraint_ReachesALayerInsideAnother()
    {
        var inner = new S4Layer<double>(sequenceLength: 8, modelDimension: 2, stateDimension: 4);
        var outer = new Composite(inner);
        var unstable = inner.NormalA.ToArray();
        for (int h = 0; h < 2; h++)
            for (int i = 0; i < 4; i++) unstable[(((h * 4) + i) * 4) + i] += 5.0;
        Load(inner.NormalA, unstable);

        outer.ConstrainParametersAfterOptimizerStep();

        Assert.NotEqual(unstable, inner.NormalA.ToArray());
    }

    [Fact]
    public void TrainingTheForecaster_AppliesTheStepConstraint()
    {
        // The financial models run their own Train, which used to skip the constraint: the state matrix drifted into the
        // right half plane and the forecaster's loss became NaN.
        using var model = new AiDotNet.Finance.Forecasting.StateSpace.S4<double>(
            new AiDotNet.NeuralNetworks.NeuralNetworkArchitecture<double>(
                InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 16, outputSize: 2),
            new AiDotNet.Models.Options.S4Options<double>
            {
                ContextLength = 16, ForecastHorizon = 2, ModelDimension = 4, StateDimension = 4, NumLayers = 1, DropoutRate = 0.0, Seed = 1,
            });
        var input = new Tensor<double>(Enumerable.Range(0, 16).Select(i => Math.Sin(0.4 * i)).ToArray(), new[] { 1, 16, 1 });
        var target = new Tensor<double>(new[] { 0.2, -0.1 }, new[] { 1, 2 });
        model.Predict(input);
        var layer = model.Layers.OfType<S4Layer<double>>().Single();
        var unstable = layer.NormalA.ToArray();
        for (int h = 0; h < 4; h++)
            for (int i = 0; i < 4; i++) unstable[(((h * 4) + i) * 4) + i] += 5.0;
        Load(layer.NormalA, unstable);

        model.Train(input, target);

        // A matrix whose symmetric part has no positive eigenvalue has no positive diagonal entry.
        var trained = layer.NormalA.ToArray();
        for (int h = 0; h < 4; h++)
            for (int i = 0; i < 4; i++) Assert.InRange(trained[(((h * 4) + i) * 4) + i], double.NegativeInfinity, 1e-9);
    }

    [AiDotNet.Attributes.ElementWiseShape]
    private sealed class Composite : LayerBase<double>
    {
        private readonly S4Layer<double> _inner;
        public Composite(S4Layer<double> inner) : base(new[] { 8, 2 }, new[] { 8, 2 }) { _inner = inner; RegisterSubLayer(inner); }
        public override bool SupportsTraining => true;
        protected override Tensor<double> ForwardTraced(Tensor<double> input) => _inner.Forward(input);
        public override void ResetState() { }
    }

    [Fact]
    public void Forward_IsCausalAndDoesNotWrapAround()
    {
        // The last input reaches the last output only: a circular convolution would carry it to the first ones.
        const int length = 33;
        var layer = new S4Layer<double>(sequenceLength: length, modelDimension: 2, stateDimension: 8);
        // C = B makes the kernel's first value positive (A is dissipative). With D = 1 and an identity output map the
        // impulse stays on the rising side of the GELU, which would flatten a negative one to the baseline.
        Load(layer.OutputMatrix, layer.InputMatrix.ToArray());
        Load(layer.Skip, new[] { 1.0, 1.0 });
        Load(layer.OutputWeights, new[] { 1.0, 0, 0, 0, 0, 1.0, 0, 0 });
        Load(layer.OutputBias, new double[4]);
        var changed = new double[length * 2];
        changed[^1] = 1.0;
        var before = layer.Forward(new Tensor<double>(new double[length * 2], new[] { 1, length, 2 })).ToArray();
        var after = layer.Forward(new Tensor<double>(changed, new[] { 1, length, 2 })).ToArray();
        AssertClose(before.Take((length - 1) * 2).ToArray(), after.Take((length - 1) * 2).ToArray(), 1e-9);
        Assert.Contains(Enumerable.Range((length - 1) * 2, 2), i => Math.Abs(before[i] - after[i]) > 1e-3);
    }

    [Fact]
    public void StateSpaceMaxLearningRate_CapsOnlyAPBAndStep()
    {
        var layer = new S4Layer<double>(8, 2, 4);
        Assert.Null(layer.OwnParameterMaxLearningRates);
        layer.StateSpaceMaxLearningRate = 0.001;
        var caps = layer.OwnParameterMaxLearningRates ?? throw new InvalidOperationException("No caps.");
        var parameters = layer.GetTrainableParameters();
        var capped = new HashSet<Tensor<double>>(new[] { layer.NormalA, layer.InputMatrix, layer.LogStep,
            layer.LowRankP ?? throw new InvalidOperationException("P is missing.") });
        int offset = 0;
        var expected = new List<(int, int, double)>();
        foreach (var parameter in parameters)
        {
            if (capped.Contains(parameter)) expected.Add((offset, parameter.Length, 0.001));
            offset += parameter.Length;
        }

        Assert.Equal(4, expected.Count);
        Assert.Equal(expected, caps.ToList());
        Assert.Equal(offset, layer.ParameterCount);
    }

    [Fact]
    public void Clone_KeepsTheStateSpaceLearningRateCap()
    {
        var layer = new S4Layer<double>(8, 2, 4) { StateSpaceMaxLearningRate = 0.001 };
        var copy = (S4Layer<double>)layer.Clone();
        Assert.Equal(0.001, copy.StateSpaceMaxLearningRate);
        Assert.Equal(layer.OwnParameterMaxLearningRates?.ToList(), copy.OwnParameterMaxLearningRates?.ToList());
    }

    [Fact]
    public void SeedAssignedAfterConstruction_RedrawsUntouchedParameters_AndKeepsSetOnes()
    {
        var a = new S4Layer<double>(8, 2, 4);
        var b = new S4Layer<double>(8, 2, 4);
        a.RandomSeed = 11;
        b.RandomSeed = 11;
        Assert.Equal(a.GetParameters().ToArray(), b.GetParameters().ToArray());

        var set = new S4Layer<double>(8, 2, 4);
        var chosen = new Vector<double>(Enumerable.Range(0, (int)set.ParameterCount).Select(i => 0.01 * i).ToArray());
        set.SetParameters(chosen);
        set.RandomSeed = 11;
        Assert.Equal(chosen.ToArray(), set.GetParameters().ToArray());
    }

    [Theory]
    [InlineData(S4Discretization.Bilinear)]
    [InlineData(S4Discretization.ZOH)]
    public void TrainingWithCompilationOn_TakesTheOrdinaryStep_AndGivesItsLossesAndWeights(S4Discretization discretization)
    {
        var eager = Train(discretization, compiled: false);
        var requested = Train(discretization, compiled: true);
        Assert.False(requested.Compiled);
        Assert.NotEqual(requested.Before, requested.After);
        Assert.All(requested.Losses.Concat(requested.After), value => Assert.False(double.IsNaN(value) || double.IsInfinity(value)));
        Assert.Equal(eager.Losses, requested.Losses);
        Assert.Equal(eager.After, requested.After);
    }

    private static (double[] Before, double[] After, double[] Losses, bool Compiled) Train(S4Discretization discretization, bool compiled)
    {
        const int length = 8, width = 4, steps = 5;
        var layer = new S4Layer<double>(length, width, 4, discretizationMethod: discretization, stateSpaceMaxLearningRate: 0.001);
        var optimizer = new AdamOptimizer<double, Tensor<double>, Tensor<double>>(null,
            new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = 0.01 });
        using var network = new NeuralNetwork<double>(new NeuralNetworkArchitecture<double>(
            InputType.TwoDimensional, NeuralNetworkTaskType.Regression, NetworkComplexity.Simple,
            inputHeight: length, inputWidth: width, outputSize: length * width,
            layers: new List<ILayer<double>> { layer }) { RandomSeed = 7 }, optimizer, new MeanSquaredErrorLoss<double>());
        Tensor<double> Wave(double shift) => new(
            Enumerable.Range(0, 3 * length * width).Select(i => Math.Sin(0.37 * i + shift)).ToArray(), new[] { 3, length, width });
        var input = Wave(0);
        var saved = TensorCodecOptions.Current;
        try
        {
            TensorCodecOptions.SetCurrent(new TensorCodecOptions { EnableCompilation = compiled });
            network.Predict(input);
            layer.SetParameters(new Vector<double>(
                Enumerable.Range(0, (int)layer.ParameterCount).Select(i => 0.4 * Math.Sin(1.7 * i + 0.3)).ToArray()));
            var before = layer.GetParameters().ToArray();
            var losses = new double[steps];
            for (int step = 0; step < steps; step++)
            {
                network.Train(input, Wave(0.7));
                losses[step] = network.GetLastLoss();
            }

            return (before, layer.GetParameters().ToArray(), losses, network.FusedSession.IsCommitted);
        }
        finally
        {
            TensorCodecOptions.SetCurrent(saved);
        }
    }
}
